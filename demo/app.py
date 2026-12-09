"""FactoryVision Streamlit 介面。"""

import hashlib
import json
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from demo.services.detector import detection_thresholds
from demo.services.inference import analyze, explain, load_model, results_at_threshold
from demo.utils.device import available_devices
from demo.utils.image import MAX_UPLOAD_MB, annotate, decode_image
from tools.factoryvision_common import stage_config

st.set_page_config(page_title="FactoryVision | 鋼材表面檢測", page_icon="🔍", layout="wide")

DEVICES = {"cpu": "CPU", "mps": "Apple MPS", "cuda:0": "NVIDIA CUDA"}
MODES = {"fixed": "固定門檻 · 0.25", "T2": "各類別 F1 · T2", "T3": "各類別 F2 · T3", "manual": "手動門檻"}
STAGE_NAMES = {"stage1": "Stage 1 · SurfaceCNN", "stage2": "Stage 2 · MobileNetV3-Small"}
CLASSES = stage_config(3)["class_order"]


@st.cache_resource(max_entries=9, show_spinner=False)
def cached_model(stage, device):
    return load_model(stage, device)


def classification_panel(classifications):
    for column, (stage, result) in zip(st.columns(2), classifications.items()):
        with column:
            st.subheader(STAGE_NAMES[stage])
            st.metric(result["class_name"], f"{result['confidence']:.2%}")
            st.caption(f"{result['device'].upper()} · {result['elapsed_ms']:.1f} ms")
            st.bar_chart(
                [{"類別": name, "信心值": score} for name, score in result["probabilities"].items()],
                x="類別", y="信心值", horizontal=True,
            )


def detection_panel(image, detection):
    predictions = detection["predictions"]
    st.caption(f"{detection['device'].upper()} · {detection['elapsed_ms']:.1f} ms · "
               f"目前保留 {len(predictions)} 個框，共 {detection['candidate_count']} 個候選框")
    st.image(annotate(image, predictions), width="stretch", caption="YOLO11n 瑕疵定位")
    if predictions:
        st.dataframe([
            {"類別": box["class_name"], "信心值": f"{box['confidence']:.2%}",
             "座標 (x1, y1, x2, y2)": ", ".join(f"{value:.1f}" for value in box["bbox"])}
            for box in predictions
        ], hide_index=True, width="stretch")
    else:
        st.info("目前門檻下沒有保留的瑕疵框。產品是否合格仍須依品檢流程確認。")
    with st.expander("查看各類別門檻"):
        st.table([{"類別": name, "門檻": value} for name, value in detection["thresholds"].items()])


def gradcam_panel(image, run_key, device):
    target = st.selectbox("共同解釋目標", CLASSES)
    cam_key = (run_key, target)
    if st.button("產生兩個模型的熱力圖"):
        with st.spinner("計算指定類別 logit 的梯度…"):
            try:
                maps = explain(image, CLASSES.index(target), device, cached_model)
            except (OSError, RuntimeError, ValueError) as error:
                st.error(f"Grad-CAM 執行失敗。{error}")
            else:
                st.session_state["cam"] = (cam_key, maps)
    saved = st.session_state.get("cam")
    if saved and saved[0] == cam_key:
        for column, (stage, result) in zip(st.columns(2), saved[1].items()):
            with column:
                st.subheader(STAGE_NAMES[stage])
                st.caption(f"{result['device'].upper()} · {result['target_layer']} · {target}")
                heatmap, overlay = st.columns(2)
                heatmap.image(result["heatmap"], width="stretch", caption="熱力圖")
                overlay.image(result["overlay"], width="stretch", caption="疊圖")
                if result["flat"]:
                    st.info("此目標的熱力圖沒有空間變化。")
        return {"target_class": target, "models": {
            stage: {key: value for key, value in result.items() if key not in ("heatmap", "overlay")}
            for stage, result in saved[1].items()
        }}
    return None


def main():
    st.title("FactoryVision")
    st.markdown("鋼材表面瑕疵辨識與定位")
    with st.sidebar:
        st.header("分析設定")
        device = st.selectbox("推論裝置", available_devices(), format_func=DEVICES.__getitem__)
        mode = st.radio("偵測門檻模式", MODES.keys(), format_func=MODES.__getitem__)
        manual = st.slider("信心值門檻", 0.01, 0.90, 0.25, 0.01) if mode == "manual" else None
        if mode in ("T2", "T3"):
            st.caption("門檻取自完整 Validation。泛化表現請參考五折保留評估。")
    uploaded = st.file_uploader("上傳鋼材表面影像", type=("jpg", "jpeg", "png"), max_upload_size=MAX_UPLOAD_MB)
    if uploaded is None:
        st.session_state.pop("image", None)
        st.session_state.pop("analysis", None)
        st.session_state.pop("cam", None)
        return

    content = uploaded.getvalue()
    digest = hashlib.sha256(content).hexdigest()
    if st.session_state.get("image", (None,))[0] != digest:
        st.session_state.pop("analysis", None)
        st.session_state.pop("cam", None)
        try:
            st.session_state["image"] = (digest, decode_image(content))
        except ValueError as error:
            st.error(str(error))
            return
    image = st.session_state["image"][1]
    run_key = (digest, device)
    if st.button("執行分析", type="primary"):
        with st.spinner("執行三個模型的單張推論…"):
            try:
                analysis = analyze(image, device, cached_model)
            except (OSError, RuntimeError, ValueError) as error:
                st.error(f"模型分析失敗。{error}")
            else:
                st.session_state["analysis"] = (run_key, analysis)
                st.session_state.pop("cam", None)
    payload = st.session_state.get("analysis")
    if not payload or payload[0] != run_key:
        st.image(image, width="content", caption="原始影像")
        return

    try:
        thresholds = detection_thresholds(mode, manual)
    except (OSError, ValueError, KeyError) as error:
        st.error(f"門檻設定無法讀取。{error}")
        return
    result = results_at_threshold(payload[1], mode, thresholds)
    actual_devices = {entry["device"] for entry in result["classifications"].values()} | {result["detection"]["device"]}
    if actual_devices != {device}:
        st.info("部分運算已切回 CPU。各模型實際使用的裝置列在結果中。")
    boxes, classifications, explanations = st.tabs(("原圖與定位", "分類結果", "Grad-CAM"))
    with boxes:
        original, output = st.columns(2)
        with original:
            st.image(image, width="stretch", caption="原始影像")
        with output:
            detection_panel(image, result["detection"])
    with classifications:
        classification_panel(result["classifications"])
    with explanations:
        cams = gradcam_panel(image, run_key, device)
    result.update({"image_name": uploaded.name, "image_sha256": digest,
                   "image_size": list(image.size), "gradcam": cams})
    st.download_button("匯出分析 JSON", json.dumps(result, ensure_ascii=False, indent=2),
                       file_name="factoryvision-analysis.json", mime="application/json", on_click="ignore")


main()
