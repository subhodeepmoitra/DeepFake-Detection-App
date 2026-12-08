from __future__ import annotations

import ipaddress
import os
import socket
from io import BytesIO
from urllib.parse import urljoin, urlparse

import requests
import streamlit as st
import torch
import torch.nn as nn
from huggingface_hub import hf_hub_download
from PIL import Image, ImageOps, UnidentifiedImageError
from torchvision import models, transforms


st.set_page_config(
    page_title="Image Authenticity Check",
    page_icon="🔎",
    layout="wide",
    initial_sidebar_state="collapsed",
)

HF_REPO_ID = os.getenv("HF_REPO_ID", "subhodeepmoitra/DeepFake_Detector")
CHECKPOINTS = {
    "Fine-tuned model": "deepfake_detector_finetuned.pth",
    "Phase 1 model": "best_model_phase1.pth",
}
MAX_IMAGE_BYTES = 15 * 800 * 800
MAX_IMAGE_PIXELS = 25_000_000
URL_TIMEOUT = (5, 15)
MAX_REDIRECTS = 4
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class DeepfakeDetector(nn.Module):
    """ResNet50 classifier matching the supplied training notebook."""

    def __init__(self) -> None:
        super().__init__()
        self.backbone = models.resnet50(weights=None)
        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()
        self.classifier = nn.Sequential(
            nn.Linear(in_features, 512),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(512),
            nn.Dropout(0.5),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(256),
            nn.Dropout(0.25),
            nn.Linear(256, 1),
        )

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.backbone(image))


@st.cache_resource(show_spinner="Loading the detector…")
def load_model(checkpoint_name: str) -> DeepfakeDetector:
    checkpoint_path = hf_hub_download(
        repo_id=HF_REPO_ID,
        filename=checkpoint_name,
        token=os.getenv("HF_TOKEN") or None,
    )
    model = DeepfakeDetector()
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.to(DEVICE).eval()
    return model


preprocess = transforms.Compose(
    [
        transforms.Resize((800, 800)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ]
)


def validate_public_url(url: str) -> str:
    parsed = urlparse(url.strip())
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError("Use a complete http:// or https:// image URL.")
    if parsed.username or parsed.password:
        raise ValueError("URLs with embedded credentials are not supported.")
    hostname = parsed.hostname.rstrip(".").lower()
    if hostname == "localhost" or hostname.endswith(".localhost"):
        raise ValueError("Local network URLs are not supported.")
    try:
        addresses = {ipaddress.ip_address(hostname)}
    except ValueError:
        try:
            addresses = {
                ipaddress.ip_address(item[4][0])
                for item in socket.getaddrinfo(hostname, None, type=socket.SOCK_STREAM)
            }
        except socket.gaierror as exc:
            raise ValueError("The image host could not be reached.") from exc
    if not addresses or any(
        not address.is_global for address in addresses
    ):
        raise ValueError("URLs must point to a public internet host.")
    return url.strip()


def fetch_image_url(url: str) -> bytes:
    current_url = validate_public_url(url)
    headers = {"User-Agent": "ImageAuthenticityCheck/0.1"}
    with requests.Session() as session:
        for redirect_count in range(MAX_REDIRECTS + 1):
            # Validate every redirect target before sending a request to it.
            current_url = validate_public_url(current_url)
            with session.get(
                current_url,
                headers=headers,
                timeout=URL_TIMEOUT,
                stream=True,
                allow_redirects=False,
            ) as response:
                if response.is_redirect:
                    location = response.headers.get("Location")
                    if not location or redirect_count >= MAX_REDIRECTS:
                        raise ValueError("The image URL redirected too many times.")
                    current_url = urljoin(current_url, location)
                    continue
                response.raise_for_status()
                content_type = response.headers.get("Content-Type", "").lower()
                if content_type and not content_type.startswith("image/"):
                    raise ValueError("That URL did not return an image.")
                declared_size = response.headers.get("Content-Length")
                if declared_size and int(declared_size) > MAX_IMAGE_BYTES:
                    raise ValueError("Images must be 15 MB or smaller.")
                body = bytearray()
                for chunk in response.iter_content(chunk_size=64 * 1024):
                    body.extend(chunk)
                    if len(body) > MAX_IMAGE_BYTES:
                        raise ValueError("Images must be 15 MB or smaller.")
                return bytes(body)
    raise ValueError("Could not fetch that image URL.")


def decode_image(data: bytes) -> Image.Image:
    if len(data) > MAX_IMAGE_BYTES:
        raise ValueError("Images must be 15 MB or smaller.")
    try:
        with Image.open(BytesIO(data)) as opened:
            if opened.width * opened.height > MAX_IMAGE_PIXELS:
                raise ValueError("The image is too large to process safely.")
            return ImageOps.exif_transpose(opened).convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError("This file could not be read as an image.") from exc


def predict(image: Image.Image, model: DeepfakeDetector) -> tuple[str, float, float]:
    tensor = preprocess(image).unsqueeze(0).to(DEVICE)
    with torch.inference_mode():
        fake_probability = torch.sigmoid(model(tensor)).item()
    label = "AI-generated / manipulated" if fake_probability >= 0.5 else "Likely authentic"
    confidence = fake_probability if fake_probability >= 0.5 else 1 - fake_probability
    return label, confidence, fake_probability


st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');
    :root { color-scheme: light; --ink: #17251f; --muted: #68776f; --green: #d9f4b5; --line: #e2eae4; }
    html, body, [data-testid="stAppViewContainer"], .stApp { background: #f4f8f4 !important; color: var(--ink); font-family: 'DM Sans', sans-serif; }
    .block-container { max-width: 1180px; padding: clamp(1rem, 3vw, 2.4rem) clamp(.8rem, 3vw, 1.5rem) 4rem; }
    h1, h2, h3 { font-family: 'Space Grotesk', sans-serif !important; color: var(--ink); }
    .hero { background: linear-gradient(135deg, #fff 0%, #edf7e9 100%); color: var(--ink); border: 1px solid #e0eadf; box-shadow: 0 12px 36px #203c2610; padding: clamp(1.5rem, 5vw, 3.3rem); border-radius: 26px; margin: .4rem 0 1.5rem; position: relative; overflow: hidden; }
    .hero:after { content: ''; position: absolute; width: 240px; height: 240px; right: -55px; top: -90px; border-radius: 50%; background: #d5efb8; opacity: .5; }
    .eyebrow { color: #477647; text-transform: uppercase; letter-spacing: .14em; font-weight: 700; font-size: .72rem; }
    .hero h1 { color: var(--ink) !important; font-size: clamp(2rem, 6vw, 3.5rem); line-height: 1.04; margin: .55rem 0 .7rem; }
    .hero p { color: #56675d; font-size: 1rem; max-width: 620px; margin: 0; }
    .section-card { background: white; border: 1px solid var(--line); border-radius: 20px; padding: 1.2rem; height: 100%; }
    .small-note { color: var(--muted); font-size: .88rem; }
    .stButton > button { border-radius: 12px; min-height: 3rem; font-weight: 700; }
    [data-testid="stFileUploader"] { border-radius: 14px; }
    [data-testid="stMetric"] { background: white; border: 1px solid var(--line); padding: 1rem; border-radius: 16px; }
    [data-testid="stTextArea"] textarea, [data-testid="stTextInput"] input { background: #fff !important; color: #17251f !important; caret-color: #477647; border: 1px solid #cfdcd1 !important; border-radius: 12px !important; }
    [data-testid="stTextArea"] textarea::placeholder { color: #87958c !important; opacity: 1; }
    [data-testid="stTextArea"] textarea:focus, [data-testid="stTextInput"] input:focus { border-color: #73a66b !important; box-shadow: 0 0 0 3px #73a66b24 !important; }
    @media (max-width: 640px) { .block-container { padding: 1rem .8rem 2rem; } .hero { border-radius: 19px; } }
    </style>
    <div class="hero">
      <div class="eyebrow">Image forensics · Prototype</div>
      <h1>Does this image<br>look real?</h1>
      <p>Upload an image or paste a public image link. The detector will estimate whether it looks authentic or AI-generated / manipulated.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown("### Detector settings")
    checkpoint_label = st.selectbox("Model checkpoint", list(CHECKPOINTS))
    st.caption("The fine-tuned checkpoint is selected by default.")
    st.divider()
    st.caption(f"Running on {'GPU' if DEVICE.type == 'cuda' else 'CPU'}")

st.markdown("### Add images")
upload_col, url_col = st.columns(2, gap="medium")
with upload_col:
    with st.container(border=True):
        st.markdown("#### Upload from your device")
        uploaded_files = st.file_uploader(
            "Choose one or more images",
            type=["jpg", "jpeg", "png", "webp", "bmp"],
            accept_multiple_files=True,
            help="JPG, PNG, WebP or BMP · up to 15 MB each",
        )
        st.markdown('<div class="small-note">Images stay in this session for analysis.</div>', unsafe_allow_html=True)
with url_col:
    with st.container(border=True):
        st.markdown("#### Paste image links")
        image_urls = st.text_area(
            "One public image URL per line",
            placeholder="https://example.com/photo.jpg",
            height=125,
            label_visibility="collapsed",
        )
        st.markdown('<div class="small-note">Direct links to public image files work best.</div>', unsafe_allow_html=True)

url_list = [line.strip() for line in (image_urls or "").splitlines() if line.strip()]
has_inputs = bool(uploaded_files or url_list)
if st.button("Analyze images", type="primary", use_container_width=True, disabled=not has_inputs):
    try:
        model = load_model(CHECKPOINTS[checkpoint_label])
        items: list[tuple[str, bytes | str]] = []
        items.extend((item.name, item.getvalue()) for item in uploaded_files or [])
        for index, url in enumerate(url_list, start=1):
            try:
                with st.spinner(f"Fetching image link {index} of {len(url_list)}…"):
                    items.append((url, fetch_image_url(url)))
            except (ValueError, requests.RequestException) as exc:
                items.append((url, str(exc)))

        st.markdown("### Results")
        columns = st.columns(1 if len(items) == 1 else 2, gap="medium")
        for index, (name, data) in enumerate(items):
            with columns[index % len(columns)]:
                try:
                    if isinstance(data, str):
                        raise ValueError(data)
                    image = decode_image(data)
                    label, confidence, fake_probability = predict(image, model)
                    st.image(image, use_container_width=True)
                    if fake_probability >= 0.5:
                        st.warning(f"**{label}** · {confidence:.0%} model confidence")
                    else:
                        st.success(f"**{label}** · {confidence:.0%} model confidence")
                    ai_col, real_col = st.columns(2, gap="small")
                    with ai_col:
                        st.metric("AI / manipulated", f"{fake_probability:.1%}")
                    with real_col:
                        st.metric("Likely real", f"{1 - fake_probability:.1%}")
                    st.progress(fake_probability, text="AI / manipulated score")
                    st.caption(name if len(name) <= 100 else f"…{name[-97:]}")
                except (ValueError, OSError) as exc:
                    st.error(f"Could not analyze this image: {exc}")
    except Exception as exc:
        st.error(
            "The detector could not load or run. Check that the Hugging Face repo is public "
            "and contains both checkpoint files. If it is private, set `HF_TOKEN` in the app secrets."
        )
        st.caption(str(exc))

st.divider()
st.caption(
    "Prototype estimate only. Image detectors can be wrong, especially after editing, compression, or when images differ from the training data. "
    "A score is not proof that an image is real or AI-generated."
)
