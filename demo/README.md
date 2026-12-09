# FactoryVision 網頁展示

上傳 JPG、JPEG 或 PNG 後，系統以原本的 SurfaceCNN、MobileNetV3-Small 與 YOLO11n checkpoint 分析單張影像。分類提供六類 softmax 信心值，定位提供瑕疵框與原始像素座標。每次分析以 batch=1、FP32 執行，預設 CPU。

## MacBook Air M1 安裝

以下指令在本分支的專案根目錄執行。採用原生 ARM64 Python 3.11，避免透過 Rosetta 安裝 x86_64 套件。建議先更新 macOS，Apple MPS 是否可用取決於系統與 PyTorch build。

```sh
# 若未安裝 Python 3.11，且使用 Homebrew
brew install python@3.11

python3.11 -c 'import platform; print(platform.machine())'  # 預期 arm64
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r demo/requirements.txt
streamlit run demo/app.py
```

開啟 Streamlit 顯示的本機網址，通常是 `http://localhost:8501`。Linux CPU 若要避免安裝 NVIDIA 套件，可先從 PyTorch 的 CPU 索引安裝 `torch==2.6.0` 與 `torchvision==0.21.0`，再安裝其餘相依。NVIDIA 機器應選用與驅動相容的 PyTorch CUDA wheels，確認 `torch.cuda.is_available()` 為真。

## 操作

1. 上傳影像，選擇裝置，按「執行分析」。可用裝置依 PyTorch 的環境偵測顯示。
2. 在側欄選固定 0.25、T2 各類別 F1、T3 各類別 F2 或手動門檻。上傳與裝置相同時，門檻調整改用已快取的 YOLO 候選框。這批候選框原以 0.001 產生並做 NMS，最多 300 框。
3. 查看原圖、定位及分類頁籤。Grad-CAM 頁籤允許選一個共同目標類別，按鈕才會運行兩個模型的梯度，並提供熱力圖與疊圖。
4. 匯出的 JSON 包含影像尺寸及 SHA-256、分類機率、門檻、保留框、執行裝置、單張計時及當前目標的 Grad-CAM 中繼資料。

首次取用的模型透過 `st.cache_resource` 延遲載入。計時包括記憶體影像前處理、傳輸、推論與輸出回 CPU，排除讀檔與載入 checkpoint，YOLO 首次呼叫可能包含框架初始化。MPS 若有不支援的運算，受影響的模型會在 CPU 重試，畫面與匯出皆記錄實際裝置。8GB 機器建議優先用 CPU、依需要求熱力圖。反覆切換裝置會在記憶體保留多份模型，重啟程序可釋放快取。上傳限 12 MB、1,200 萬像素。

六個分類類別都是瑕疵類，softmax 會在六類中給出相對分數。沒有保留的 YOLO 框時，產品仍須依品檢流程確認。各類門檻來自既有 Validation，完整資料與五折保留結果見 [門檻報告](../audits/threshold_optimization/README.md)。
