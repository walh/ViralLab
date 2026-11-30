"""Viralytics — TikTok-inspired interactive showcase for the original trained model."""
from pathlib import Path
import html
import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

margin-top: 4rem;
    padding: 28px 0 18px;
    border-top: 1px solid #293544;
    color: #aebbd0;
    font-size: 13px;
}

.virallab-footer-heading {
    color: #25F4EE;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 1.5px;
    margin-bottom: 12px;
}

.virallab-team-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 12px 20px;
    margin: 18px 0 24px;
}

.virallab-member {
    color: #ffffff;
    font-size: 14px;
}

.virallab-member::before {
    content: "●";
    color: #FE2C55;
    margin-right: 10px;
}

.virallab-footer-bottom {
    border-top: 1px solid #293544;
    padding-top: 20px;
    margin-top: 22px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 16px;
}

.virallab-developer-credit {
    text-align: right;
}

.virallab-developer-label {
    color: #aebbd0;
    font-size: 12px;
    margin-bottom: 5px;
}

.virallab-footer a {
    color: #25F4EE !important;
    text-decoration: none;
    font-weight: 600;
    font-size: 13px;
}

.virallab-footer a:hover {
    color: #FE2C55 !important;
}

.virallab-copyright {
    color: #8794a8;
    font-size: 11px;
}

@media (max-width: 480px) {
    .virallab-team-grid {
        grid-template-columns: 1fr;
    }

    .virallab-developer-credit {
        text-align: left;
    }
}
</style>

<div class="virallab-footer">
<div class="virallab-footer-heading">THE TEAM BEHIND VIRALYTICS</div>
<div>A collaborative data mining project by</div>

<div class="virallab-team-grid">
<div class="virallab-member">
<a href="https://github.com/walh"
   target="_blank"
   rel="noopener noreferrer">
Walh Altayyar
</a>
</div>
<div class="virallab-member">
<a href="https://github.com/latifa0611"
   target="_blank"
   rel="noopener noreferrer">
Latifa Alrasheed
</a>
</div>
<div class="virallab-member">Reelam Alasmari</div>
<div class="virallab-member">Aljohara Alhazzani</div>
<div class="virallab-member">Randah Alrefay</div>
<div class="virallab-member">Fatimah Babtain</div>
</div>

<div class="virallab-footer-bottom">
<span class="virallab-copyright">
© 2026 Viralytics. All rights reserved.
</span>

<div class="virallab-developer-credit">
<div class="virallab-developer-label">
Website designed &amp; developed by
</div>
<a href="https://github.com/walh"
target="_blank"
rel="noopener noreferrer">
GitHub · @walhaltayyar
</a>
</div>
</div>
</div>
"""), unsafe_allow_html=True)

