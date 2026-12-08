# PR 標題

擴充 FactoryVision 門檻評估、分類 Grad-CAM 與 Streamlit 檢測展示

## PR 描述

沿用現有三個 checkpoint，加入 YOLO 信心值門檻的全資料掃描及五折分組保留評估。可由 Streamlit 上傳單張鋼材影像，查看兩組分類機率、YOLO 瑕疵框與逐模型推論計時。門檻切換只重新篩選快取候選框。分類 Grad-CAM 提供同圖、同一目標類別的兩模型比較。

### 實驗結果

- 固定 0.25 的基準完整重現，446 TP、185 FP、195 FN。
- 保留折中，T2 使 Crazing Recall 從 23.53% 提高至 39.22%，整體 Micro F1 從 70.13% 提高至 70.22%。
- T3 使 Crazing Recall 提高至 60.78%，整體少漏 68 框，增加 285 個誤檢。原模型 mAP 沿用提交紀錄。

### 驗證及限制

- Python 語法、13 項 CPU 單元測試、三個原 checkpoint 及 Chromium 上傳至匯出流程已通過。MPS／CUDA 需實機驗收。
- 270 張原始分類驗證圖已用 CPU 重跑，兩模型的 Top-1 預測均與原提交相符。提供每類五張的配對 Grad-CAM、Stage 1 全部六張錯分的逐張分析。Stage 2 在同一驗證集無錯分。
- 維持原專案提交成果，差異範圍限於新工具、報告、Demo、測試與文件。

Base `main`，head `feature/factoryvision-enhancement`。
