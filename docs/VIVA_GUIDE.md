# Viva guide (short)

**Problem:** Scanned signatures are noisy. We enhance them without destroying strokes, then measure how similar a query is
to a signer's genuine references. It is similarity-based verification, not proof of identity.

**Pipeline:** gray -> resize -> median filter (salt-and-pepper noise) -> background removal (closing estimates paper, divide)
-> CLAHE -> Otsu or adaptive threshold -> tiny open/close + small-component removal -> crop, resize, centre -> skeleton.

**Why small morphology kernels?** Pen strokes are 1-3 pixels thick. Big kernels erase them. We measure this with SSIM and skeleton overlap.

**Features:** Shape (Hu moments, aspect ratio, area), HOG (stroke direction), Texture (LBP, GLCM), Stroke (skeleton length, endpoints, junctions, density).

**Distances:** Euclidean (straight line), Cosine (angle), SSIM (image structure similarity).

**Decision:** score = mean distance to references / reference spread. score <= threshold -> Likely Genuine Match.

**No leakage:** validation and test signers are different people; references are never queries; threshold from validation only.

**Metrics:** FAR = forged accepted, FRR = genuine rejected, EER = FAR equals FRR, ROC/AUC = threshold-independent quality.

**Limitations (say these yourself):** skilled forgeries are hard; thresholds depend on the data; one dataset; features are hand-made.

**Bangla notes:**
- Threshold = সীমারেখা। দূরত্ব এর চেয়ে ছোট হলে "Genuine", বড় হলে "Mismatch"।
- FAR = ভুয়া সই ভুলে গ্রহণ করার হার; FRR = আসল সই ভুলে বাতিল করার হার।
- Data leakage = test এর তথ্য আগেই threshold বা model ঠিক করতে ব্যবহার করে ফেলা। এতে ফলাফল মিথ্যা ভালো দেখায়।
