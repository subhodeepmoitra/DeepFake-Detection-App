# Image Authenticity Check

A mobile-friendly Streamlit prototype for scoring uploaded images and public image URLs with the ResNet50 classifier trained in `deepfake-1.ipynb`.

## Run locally

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

On first analysis, the app downloads the selected checkpoint from Hugging Face. It defaults to `deepfake_detector_finetuned.pth`; the sidebar also lets you choose `best_model_phase1.pth`.

## Hugging Face settings

By default, the app reads from `subhodeepmoitra/DeepFake_Detector`. To use another repository, set `HF_REPO_ID`. For a private repository, set `HF_TOKEN` as an environment variable or in Streamlit secrets.

For Streamlit Community Cloud, deploy this repository, set the app entry point to `app.py`, and add `requirements.txt`. Add secrets only if the model repository is private.

## Notes

- Inference uses the notebook's 1024 × 1024 resize and ImageNet normalization.
- Uploaded and fetched images are limited to 15 MB; oversized decoded images are rejected.
- URL fetching accepts public HTTP(S) hosts and checks redirect destinations.
- The displayed score is a model estimate. It is not proof of authenticity, and performance may vary for images unlike the notebook dataset.
