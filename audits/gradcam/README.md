# 分類模型的 Grad-CAM 比較

以使用者提供的課程分類驗證集實測，共 270 張 200×200 PNG，每類 45 張。兩個模型都使用既有 checkpoint，在 Linux CPU（Python 3.11.18、PyTorch 2.6.0+cpu、Torchvision 0.21.0+cpu）逐張推論。540 筆預測的影像 ID、真值與 Top-1 類別均與原提交紀錄相符。驗證集 ZIP 的 SHA-256 為 `5cf6ffcd2b251662d1e5e95038baa6546b385ff205b5164f2593952b9435c783`。

| 模型 | 正確／總張數 | 準確率 | 錯分 |
| --- | ---: | ---: | ---: |
| Stage 1 SurfaceCNN | 264／270 | 97.78% | 6 |
| Stage 2 MobileNetV3-Small | 270／270 | 100.00% | 0 |

[30 張成對總覽](comparison_grid.png)以種子 42 從每類取五張。每張以同一真值類別解釋兩個模型，共 60 張熱力圖。以 scratches 為例，Stage 2 的 VAL_0240、VAL_0252、VAL_0254 熱區分別呈水平或垂直帶，方向與可見細線相符。Stage 1 在這幾張圖的熱區多分布在細線周圍。

## 全部六張錯分影像

[錯分影像總覽](failure_comparison.png)每列先放原圖，再依序比較 Stage 1 真值、Stage 1 錯誤預測、Stage 2 真值、Stage 2 針對 Stage 1 錯誤類別的疊圖。下表三個百分比分別為 Stage 1 錯誤類別、Stage 1 真值類別、Stage 2 真值類別的 softmax 信心值。

| 影像 | Stage 1 錯分方向 | Stage 1 錯誤類 | Stage 1 真值類 | Stage 2 真值類 | 疊圖觀察 |
| --- | --- | ---: | ---: | ---: | --- |
| VAL_0082 | inclusion → pitted_surface | 77.89% | 22.08% | 58.74% | Stage 1 的兩個目標都在大片背景上呈現相似熱區，中上方縱向暗痕附近反應較弱。Stage 2 真值熱區集中在中上方的縱向紋理，對照目標則偏向左右邊緣。 |
| VAL_0083 | inclusion → pitted_surface | 67.76% | 32.24% | 99.59% | Stage 1 真值圖在多處中央暗痕附近出現低反應區，錯誤目標在大部分畫面呈較均勻反應。Stage 2 真值熱區靠近中央縱向暗痕群。 |
| VAL_0144 | pitted_surface → inclusion | 49.57% | 43.24% | 99.91% | 原圖為細密紋理帶有亮暗漸層。Stage 1 兩個目標均在中下半部形成大片熱區，分數相差約 6.32 個百分點。Stage 2 真值熱區偏上緣，對照目標的反應分散在下緣與局部區域。 |
| VAL_0159 | pitted_surface → crazing | 95.43% | 1.28% | 99.88% | 原圖兼有細密斑點與中央縱向暗帶。Stage 1 錯誤目標的熱區分布在暗帶兩側紋理，Stage 2 真值反應偏左側細斑區。 |
| VAL_0160 | pitted_surface → crazing | 75.41% | 13.87% | 99.97% | Stage 1 真值熱區集中在左側亮區，錯誤目標的反應偏中央及右側斑駁區。Stage 2 真值熱區以左側細斑區為主。 |
| VAL_0177 | pitted_surface → scratches | 62.05% | 19.40% | 99.31% | 原圖整體偏暗。Stage 1 真值圖在左側有兩處局部高反應，錯誤目標則呈大片反應。Stage 2 真值熱區偏左上及左下角，對照目標有一個偏左的局部熱點。 |

Stage 1 的錯分集中在 `pitted_surface`（4／45）與 `inclusion`（2／45）。原稽核對 VAL_0083、VAL_0159、VAL_0160、VAL_0177 都有與訓練裁切共享像素的紀錄，最大已確認重疊面積分別占 47.70%、53.86%、57.81%、30.15%。其餘兩張未出現在該稽核的 ≥25% 清單。這些影像可用來觀察模型差異，Stage 2 的 270／270 仍屬原驗證集表現。分類圖僅有整張類別標註，熱區的位置描述屬定性觀察。

## 產生驗證集結果

取得課程提供的 `FactoryVision_DataSet.zip`，參照 [資料盤點](../../dataset_audit.json) 核對來源，解壓後把 `STUDENT_PUBLIC` 放在 `data/`。程式讀取 `STUDENT_PUBLIC/classification/validation/<class>/*.png`，六類均須包含至少五張。安裝方式見 [Demo 說明](../../demo/README.md)。

```sh
python tools/visualize_gradcam.py --data-root data/STUDENT_PUBLIC --device cpu --failure-limit 270
# Apple Silicon 可用 --device mps，NVIDIA 可用 --device cuda:0
```

程式逐張分類，預設 seed 42 從每類抽五張，同一張圖以真值類別為目標比較兩個模型。再依錯分時的 softmax 信心值排序，預設每個模型最多取五個案例，此次令上限為驗證集總張數以涵蓋全部錯分，分別以真值與錯誤預測為目標，看兩個模型在同一條件下的響應。兩個模型沿用各自的灰階／RGB、尺寸、正規化設定。程式在前向時擷取 SurfaceCNN 末端卷積與 MobileNetV3-Small 末端卷積區塊的空間特徵圖，用指定類別 logit 的空間平均梯度當作通道權重。經 ReLU 和圖內正規化後，將熱力圖縮放至原圖尺寸並疊合。若整張圖沒有空間變化，清單中的 `flat` 會標示，原圖保留原色。

有完整資料時會產生 `predictions.csv`（全部驗證樣本、兩個模型）、`sample_manifest.csv`、`comparison_grid.png`、`run_report.md`、`stage1/`、`stage2/` 與 `failure_cases/`，最後三個目錄存原圖、熱力圖及疊圖。若模型在這批驗證樣本全對，該模型沒有錯分案例可輸出。分析只依清單中列出的當次結果。

## 解讀限制

深淺是同一熱力圖內的相對值，兩個模型的原始特徵圖解析度不同。視覺化可協助檢查分類時較敏感的區域，無法單獨證明統計泛化能力或排除資料洩漏。原分類資料已確認有跨 Train／Validation 的裁切重疊，另見 [資料稽核](../stage2_validation_audit.json)。
