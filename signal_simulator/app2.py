import streamlit as st
import numpy as np
from scipy import signal as scipy_signal
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ─── PAGE CONFIG ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Signal Simulator", page_icon="📡",
    layout="wide", initial_sidebar_state="expanded"
)

# ─── CSS ────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Share+Tech+Mono&family=Rajdhani:wght@300;400;500;600;700&family=Orbitron:wght@400;700;900&display=swap');
html,body,[class*="css"]{background-color:#0a0a0a!important;color:#c8c8c8!important;font-family:'Rajdhani',sans-serif;}
.stApp{background:#0a0a0a;background-image:radial-gradient(ellipse at 10% 10%,rgba(0,255,140,.04) 0%,transparent 60%),radial-gradient(ellipse at 90% 90%,rgba(0,180,255,.04) 0%,transparent 60%);}
section[data-testid="stSidebar"]{background:#0f0f0f!important;border-right:1px solid #1e1e1e!important;}
.stSlider label,.stSelectbox label,.stRadio label{color:#00ff8c!important;font-family:'Share Tech Mono',monospace!important;font-size:.78rem!important;letter-spacing:.08em!important;text-transform:uppercase!important;}
.stSelectbox div[data-baseweb="select"]>div{background:#141414!important;border:1px solid #2a2a2a!important;color:#c8c8c8!important;border-radius:4px!important;}
[data-testid="metric-container"]{background:#111111!important;border:1px solid #1e1e1e!important;border-radius:8px!important;padding:1rem!important;position:relative;overflow:hidden;}
[data-testid="metric-container"]::before{content:'';position:absolute;top:0;left:0;width:3px;height:100%;background:linear-gradient(180deg,#00ff8c,#00b4ff);}
[data-testid="metric-container"] [data-testid="stMetricLabel"]{color:#666!important;font-family:'Share Tech Mono',monospace!important;font-size:.7rem!important;letter-spacing:.1em!important;text-transform:uppercase!important;}
[data-testid="metric-container"] [data-testid="stMetricValue"]{color:#00ff8c!important;font-family:'Orbitron',monospace!important;font-size:1.4rem!important;font-weight:700!important;}
.section-header{font-family:'Orbitron',monospace;font-size:.7rem;font-weight:700;color:#00ff8c;letter-spacing:.25em;text-transform:uppercase;padding:.3rem .8rem;border-left:2px solid #00ff8c;background:rgba(0,255,140,.04);margin-bottom:.5rem;}
.main-title{font-family:'Orbitron',monospace;font-size:2rem;font-weight:900;letter-spacing:.15em;color:#fff;text-shadow:0 0 30px rgba(0,255,140,.3);line-height:1.2;}
.main-subtitle{font-family:'Share Tech Mono',monospace;font-size:.8rem;color:#444;letter-spacing:.2em;text-transform:uppercase;margin-top:.3rem;}
.stTabs [data-baseweb="tab-list"]{background:#0f0f0f!important;border-bottom:1px solid #1e1e1e!important;gap:0!important;}
.stTabs [data-baseweb="tab"]{background:transparent!important;color:#444!important;font-family:'Share Tech Mono',monospace!important;font-size:.75rem!important;letter-spacing:.1em!important;text-transform:uppercase!important;border-radius:0!important;padding:.6rem 1.2rem!important;border-bottom:2px solid transparent!important;}
.stTabs [aria-selected="true"]{color:#00ff8c!important;border-bottom:2px solid #00ff8c!important;background:rgba(0,255,140,.04)!important;}
hr{border-color:#1e1e1e!important;}
::-webkit-scrollbar{width:4px;height:4px;}
::-webkit-scrollbar-track{background:#0a0a0a;}
::-webkit-scrollbar-thumb{background:#2a2a2a;border-radius:2px;}
.pipeline-step{display:inline-block;font-family:'Share Tech Mono',monospace;font-size:.7rem;color:#00ff8c;border:1px solid rgba(0,255,140,.2);background:rgba(0,255,140,.06);padding:.25rem .6rem;border-radius:2px;letter-spacing:.08em;}
.pipeline-arrow{color:#333;padding:0 .3rem;font-size:.9rem;}
.mod-badge{display:inline-block;font-family:'Share Tech Mono',monospace;font-size:.65rem;color:#00b4ff;border:1px solid rgba(0,180,255,.25);background:rgba(0,180,255,.06);padding:.2rem .5rem;border-radius:2px;letter-spacing:.1em;margin-left:.5rem;}
</style>
""", unsafe_allow_html=True)

# ─── COLORS (all valid: 6-digit hex or rgba()) ───────────────────────────────
C = {
    'green':        '#00ff8c',
    'blue':         '#00b4ff',
    'orange':       '#ff6e00',
    'red':          '#ff2d55',
    'yellow':       '#ffd600',
    'purple':       '#bf5fff',
    'green_fill':   'rgba(0,255,140,0.08)',
    'blue_fill':    'rgba(0,180,255,0.08)',
    'orange_fill':  'rgba(255,110,0,0.08)',
    'red_fill':     'rgba(255,45,85,0.08)',
    'yellow_fill':  'rgba(255,214,0,0.06)',
    'green_dim':    'rgba(0,255,140,0.25)',
    'blue_dim':     'rgba(0,180,255,0.25)',
}

# ─── BASE LAYOUT ─────────────────────────────────────────────────────────────
def base_layout(title='', height=280):
    return dict(
        paper_bgcolor='#0d0d0d', plot_bgcolor='#0d0d0d',
        font=dict(family='Share Tech Mono, monospace', color='#555', size=10),
        title=dict(text=title,
                   font=dict(family='Orbitron, monospace', size=11, color='#555'), x=0.01),
        xaxis=dict(gridcolor='#1a1a1a', linecolor='#222', tickcolor='#333',
                   zerolinecolor='#222', zerolinewidth=1),
        yaxis=dict(gridcolor='#1a1a1a', linecolor='#222', tickcolor='#333',
                   zerolinecolor='#222', zerolinewidth=1),
        legend=dict(bgcolor='#111', bordercolor='#222', borderwidth=1,
                    font=dict(size=9, color='#888')),
        margin=dict(l=55, r=20, t=45, b=45),
        height=height,
    )

AXIS = dict(gridcolor='#1a1a1a', linecolor='#222', tickcolor='#333',
            zerolinecolor='#222', zerolinewidth=1)

# ═══════════════════════════════════════════════════════════════════════════
# MODULE 1 — FOURIER SERIES SIGNAL ANALYSIS
# ═══════════════════════════════════════════════════════════════════════════

def generate_signal(sig_type, freq, fs=2000, duration=0.5):
    t = np.linspace(0, duration, int(fs * duration), endpoint=False)
    if sig_type == 'Sine Wave':
        x = np.sin(2 * np.pi * freq * t)
    elif sig_type == 'Square Wave':
        x = scipy_signal.square(2 * np.pi * freq * t)
    elif sig_type == 'Sawtooth':
        x = scipy_signal.sawtooth(2 * np.pi * freq * t)
    elif sig_type == 'Triangle':
        x = scipy_signal.sawtooth(2 * np.pi * freq * t, width=0.5)
    elif sig_type == 'AM Signal':
        carrier = np.sin(2 * np.pi * freq * t)
        mod = 0.5 * (1 + np.sin(2 * np.pi * (freq / 10) * t))
        x = carrier * mod
    elif sig_type == 'FM Signal':
        mod = np.sin(2 * np.pi * (freq / 5) * t)
        x = np.sin(2 * np.pi * freq * t + 5 * mod)
    else:
        x = np.sin(2 * np.pi * freq * t)
    return t, x


def fourier_analysis(x, fs=2000):
    """f(x)=a0/2+Σ[an·cos(nπx/L)+bn·sin(nπx/L)]"""
    N = len(x)
    X = np.fft.rfft(x)
    freqs = np.fft.rfftfreq(N, d=1.0 / fs)
    magnitude = np.abs(X) / (N / 2)
    phase = np.angle(X, deg=True)
    a0 = 2 * X[0].real / N
    an = 2 * X[1:].real / N
    bn = -2 * X[1:].imag / N
    return freqs, magnitude, phase, a0, an, bn

# ═══════════════════════════════════════════════════════════════════════════
# NOISE SIMULATION
# ═══════════════════════════════════════════════════════════════════════════

def add_noise(x, noise_type, noise_level, fs=2000):
    N = len(x)
    if noise_type == 'Gaussian (AWGN)':
        noise = np.random.normal(0, noise_level, N)
    elif noise_type == 'White Noise':
        noise = np.random.uniform(-noise_level, noise_level, N)
    elif noise_type == 'Impulse':
        noise = np.zeros(N)
        idx = np.random.randint(0, N, max(1, int(N * 0.02 * noise_level)))
        noise[idx] = np.random.choice([-1, 1], len(idx)) * noise_level * 5
    elif noise_type == 'Pink (1/f)':
        white = np.random.randn(N)
        fft_w = np.fft.rfft(white)
        fi = np.arange(1, len(fft_w))
        fft_w[1:] /= np.sqrt(fi)
        noise = np.fft.irfft(fft_w, N) * noise_level
    elif noise_type == 'Interference (Tone)':
        t_ = np.linspace(0, N / fs, N, endpoint=False)
        noise = noise_level * np.sin(2 * np.pi * 300 * t_)
    else:
        noise = np.random.normal(0, noise_level, N)
    return x + noise, noise

# ═══════════════════════════════════════════════════════════════════════════
# MODULE 2 — Z-TRANSFORM DIGITAL FILTERING
# ═══════════════════════════════════════════════════════════════════════════

def design_filter(ftype, cutoff, order, fs=2000, bandwidth=None):
    """H(z)=Y(z)/X(z)"""
    nyq = fs / 2.0
    wn = np.clip(cutoff / nyq, 0.001, 0.999)
    if ftype == 'Low-Pass':
        b, a = scipy_signal.butter(order, wn, btype='low')
    elif ftype == 'High-Pass':
        b, a = scipy_signal.butter(order, wn, btype='high')
    elif ftype == 'Band-Pass':
        bw = bandwidth or cutoff * 0.5
        lo = np.clip((cutoff - bw / 2) / nyq, 0.001, 0.998)
        hi = np.clip((cutoff + bw / 2) / nyq, 0.002, 0.999)
        if lo >= hi: hi = lo + 0.01
        b, a = scipy_signal.butter(order, [lo, hi], btype='band')
    elif ftype == 'Notch':
        bw = bandwidth or cutoff * 0.1
        Q = cutoff / max(bw, 1.0)
        b, a = scipy_signal.iirnotch(wn, Q)
    elif ftype == 'Chebyshev I':
        b, a = scipy_signal.cheby1(order, 1.0, wn, btype='low')
    elif ftype == 'Chebyshev II':
        b, a = scipy_signal.cheby2(order, 40, wn, btype='low')
    elif ftype == 'Elliptic':
        b, a = scipy_signal.ellip(order, 0.5, 40, wn, btype='low')
    elif ftype == 'Bessel':
        b, a = scipy_signal.bessel(order, wn, btype='low', norm='phase')
    else:
        b, a = scipy_signal.butter(order, wn, btype='low')
    return b, a


def apply_filter(x, b, a):
    return scipy_signal.filtfilt(b, a, x)


def filter_freq_response(b, a, fs=2000):
    w, h = scipy_signal.freqz(b, a, worN=2048, fs=fs)
    return w, 20 * np.log10(np.abs(h) + 1e-12), np.angle(h, deg=True)

# ═══════════════════════════════════════════════════════════════════════════
# METRICS
# ═══════════════════════════════════════════════════════════════════════════

def calculate_snr(signal, noisy):
    noise = noisy - signal
    p_sig = np.mean(signal ** 2)
    p_noise = np.mean(noise ** 2)
    return 10 * np.log10(p_sig / p_noise) if p_noise > 1e-12 else 99.9


def calculate_thd(x, fs=2000):
    _, mag, _, _, _, _ = fourier_analysis(x, fs)
    idx = np.argsort(mag)[::-1]
    if len(idx) < 2: return 0.0
    fund = mag[idx[0]]
    harm_sq = np.sum(mag[idx[1:10]] ** 2)
    return 100 * np.sqrt(harm_sq) / (fund + 1e-12)

# ═══════════════════════════════════════════════════════════════════════════
# PLOT FUNCTIONS  — NO 8-DIGIT HEX ANYWHERE
# ═══════════════════════════════════════════════════════════════════════════

def plot_three_waveforms(t, original, noisy, filtered, window_ms=60):
    """Three-panel stacked waveform: Original / Noisy / Filtered"""
    n = min(int(window_ms / 1000 * len(t) / (t[-1] - t[0])), len(t))
    ts = t[:n] * 1000

    fig = make_subplots(rows=3, cols=1, shared_xaxes=True,
                        vertical_spacing=0.06, row_heights=[1, 1, 1])

    # Original — green
    fig.add_trace(go.Scatter(x=ts, y=original[:n], name='Original Signal',
        line=dict(color=C['green'], width=2.0),
        fill='tozeroy', fillcolor=C['green_fill'], mode='lines'), row=1, col=1)

    # Noisy — orange + dim original ref
    fig.add_trace(go.Scatter(x=ts, y=noisy[:n], name='Noisy (Received)',
        line=dict(color=C['orange'], width=1.2),
        fill='tozeroy', fillcolor=C['orange_fill'], mode='lines'), row=2, col=1)
    fig.add_trace(go.Scatter(x=ts, y=original[:n], name='_ref',
        line=dict(color=C['green_dim'], width=1.0, dash='dot'),
        mode='lines', showlegend=False), row=2, col=1)

    # Filtered — blue + dim original ref
    fig.add_trace(go.Scatter(x=ts, y=filtered[:n], name='Filtered Output',
        line=dict(color=C['blue'], width=2.0),
        fill='tozeroy', fillcolor=C['blue_fill'], mode='lines'), row=3, col=1)
    fig.add_trace(go.Scatter(x=ts, y=original[:n], name='_ref2',
        line=dict(color=C['green_dim'], width=1.0, dash='dot'),
        mode='lines', showlegend=False), row=3, col=1)

    fig.update_layout(
        paper_bgcolor='#0d0d0d', plot_bgcolor='#0d0d0d',
        font=dict(family='Share Tech Mono, monospace', color='#555', size=10),
        title=dict(text='SIGNAL WAVEFORMS — Original  ·  Noisy  ·  Filtered',
                   font=dict(family='Orbitron, monospace', size=12, color='#555'), x=0.01),
        margin=dict(l=60, r=20, t=55, b=45),
        height=540,
        legend=dict(bgcolor='#111', bordercolor='#222', borderwidth=1,
                    font=dict(size=9, color='#888'),
                    orientation='h', y=1.05, x=0),
        hovermode='x unified',
    )
    for i in range(1, 4):
        fig.update_xaxes(**AXIS, row=i, col=1)
        fig.update_yaxes(**AXIS, title_text='Amplitude', row=i, col=1)
    fig.update_xaxes(title_text='Time (ms)', row=3, col=1)

    fig.update_layout(annotations=[
        dict(text='① ORIGINAL', x=0.01, xref='paper', y=1.00, yref='paper',
             font=dict(size=8, color=C['green'], family='Orbitron, monospace'),
             showarrow=False, xanchor='left'),
        dict(text='② NOISY RECEIVED', x=0.01, xref='paper', y=0.65, yref='paper',
             font=dict(size=8, color=C['orange'], family='Orbitron, monospace'),
             showarrow=False, xanchor='left'),
        dict(text='③ FILTERED OUTPUT', x=0.01, xref='paper', y=0.30, yref='paper',
             font=dict(size=8, color=C['blue'], family='Orbitron, monospace'),
             showarrow=False, xanchor='left'),
    ])
    return fig


def plot_overlay(t, original, noisy, filtered, window_ms=40):
    """All signals on one axis for direct comparison"""
    n = min(int(window_ms / 1000 * len(t) / (t[-1] - t[0])), len(t))
    ts = t[:n] * 1000
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=ts, y=original[:n], name='Original',
        line=dict(color=C['green'], width=2.2), mode='lines'))
    fig.add_trace(go.Scatter(x=ts, y=noisy[:n], name='Noisy',
        line=dict(color=C['orange'], width=1.0), mode='lines', opacity=0.65))
    fig.add_trace(go.Scatter(x=ts, y=filtered[:n], name='Filtered',
        line=dict(color=C['blue'], width=2.2), mode='lines'))
    layout = base_layout('OVERLAY COMPARISON — 40ms Window', height=300)
    layout['xaxis']['title'] = 'Time (ms)'
    layout['yaxis']['title'] = 'Amplitude'
    layout['hovermode'] = 'x unified'
    fig.update_layout(**layout)
    return fig


def plot_noise(t, noise, window_ms=60):
    n = min(int(window_ms / 1000 * len(t) / (t[-1] - t[0])), len(t))
    ts = t[:n] * 1000
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=ts, y=noise[:n], name='Noise',
        line=dict(color=C['red'], width=1.0),
        fill='tozeroy', fillcolor=C['red_fill'], mode='lines'))
    layout = base_layout('④ ISOLATED NOISE COMPONENT', height=220)
    layout['xaxis']['title'] = 'Time (ms)'
    layout['yaxis']['title'] = 'Amplitude'
    fig.update_layout(**layout)
    return fig


def plot_spectrum_panels(freqs_o, mag_o, freqs_n, mag_n, freqs_f, mag_f):
    """Three stacked frequency spectra"""
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True,
                        vertical_spacing=0.06, row_heights=[1, 1, 1])
    data = [
        ('Original Signal', freqs_o, mag_o, C['green'],  C['green_fill']),
        ('Noisy Signal',    freqs_n, mag_n, C['orange'], C['orange_fill']),
        ('Filtered Signal', freqs_f, mag_f, C['blue'],   C['blue_fill']),
    ]
    for row, (label, freqs, mag, col, fill) in enumerate(data, 1):
        fig.add_trace(go.Scatter(x=freqs, y=mag, name=label,
            line=dict(color=col, width=1.5),
            fill='tozeroy', fillcolor=fill, mode='lines'), row=row, col=1)

    fig.update_layout(
        paper_bgcolor='#0d0d0d', plot_bgcolor='#0d0d0d',
        font=dict(family='Share Tech Mono, monospace', color='#555', size=10),
        title=dict(text='FOURIER FREQUENCY SPECTRUM — Module 1',
                   font=dict(family='Orbitron, monospace', size=12, color='#555'), x=0.01),
        margin=dict(l=60, r=20, t=55, b=45),
        height=510,
        legend=dict(bgcolor='#111', bordercolor='#222', borderwidth=1,
                    font=dict(size=9, color='#888'),
                    orientation='h', y=1.05, x=0),
    )
    for i in range(1, 4):
        fig.update_xaxes(**AXIS, row=i, col=1)
        fig.update_yaxes(**AXIS, title_text='Magnitude', row=i, col=1)
    fig.update_xaxes(title_text='Frequency (Hz)', row=3, col=1)

    fig.update_layout(annotations=[
        dict(text='① ORIGINAL', x=0.01, xref='paper', y=1.00, yref='paper',
             font=dict(size=8, color=C['green'], family='Orbitron, monospace'),
             showarrow=False, xanchor='left'),
        dict(text='② NOISY', x=0.01, xref='paper', y=0.65, yref='paper',
             font=dict(size=8, color=C['orange'], family='Orbitron, monospace'),
             showarrow=False, xanchor='left'),
        dict(text='③ FILTERED', x=0.01, xref='paper', y=0.30, yref='paper',
             font=dict(size=8, color=C['blue'], family='Orbitron, monospace'),
             showarrow=False, xanchor='left'),
    ])
    return fig


def plot_fourier_coeffs(x, fs, title_suffix=''):
    _, _, _, a0, an, bn = fourier_analysis(x, fs)
    n = min(24, len(an))
    ns = np.arange(1, n + 1)
    fig = go.Figure()
    fig.add_trace(go.Bar(x=ns, y=an[:n], name='aₙ (cosine)',
        marker_color=C['green'], opacity=0.85,
        marker_line_color='#0a0a0a', marker_line_width=0.5))
    fig.add_trace(go.Bar(x=ns, y=bn[:n], name='bₙ (sine)',
        marker_color=C['blue'], opacity=0.85,
        marker_line_color='#0a0a0a', marker_line_width=0.5))
    layout = base_layout(f'FOURIER COEFFICIENTS aₙ / bₙ  {title_suffix}', height=260)
    layout['xaxis']['title'] = 'Harmonic n'
    layout['yaxis']['title'] = 'Coefficient Value'
    layout['barmode'] = 'group'
    fig.update_layout(**layout)
    return fig


def plot_filter_response(b, a, fs, cutoff, ftype):
    w, gain, phase = filter_freq_response(b, a, fs)
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.10)
    fig.add_trace(go.Scatter(x=w, y=gain, name='|H(z)| dB',
        line=dict(color=C['blue'], width=2.0),
        fill='tozeroy', fillcolor=C['blue_fill']), row=1, col=1)
    fig.add_trace(go.Scatter(x=w, y=phase, name='Phase',
        line=dict(color=C['purple'], width=1.4)), row=2, col=1)
    fig.update_layout(
        paper_bgcolor='#0d0d0d', plot_bgcolor='#0d0d0d',
        font=dict(family='Share Tech Mono, monospace', color='#555', size=10),
        title=dict(text=f'H(z) FILTER RESPONSE — {ftype}',
                   font=dict(family='Orbitron, monospace', size=12, color='#555'), x=0.01),
        margin=dict(l=60, r=20, t=55, b=45), height=390,
        legend=dict(bgcolor='#111', bordercolor='#222', borderwidth=1,
                    font=dict(size=9, color='#888')),
        showlegend=False,
    )
    for i in range(1, 3):
        fig.update_xaxes(**AXIS, row=i, col=1)
        fig.update_yaxes(**AXIS, row=i, col=1)
    fig.update_yaxes(title_text='Gain (dB)', row=1, col=1)
    fig.update_yaxes(title_text='Phase (°)', row=2, col=1)
    fig.update_xaxes(title_text='Frequency (Hz)', row=2, col=1)
    # Use rgba string — never 8-digit hex
    fig.add_vline(x=cutoff, line=dict(color='rgba(255,110,0,0.45)', width=1.5, dash='dash'))
    return fig


def plot_pole_zero(b, a):
    zz = np.roots(b)
    zp = np.roots(a)
    theta = np.linspace(0, 2 * np.pi, 300)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=np.cos(theta), y=np.sin(theta), mode='lines',
        line=dict(color='rgba(80,80,80,0.5)', width=1.2, dash='dot'),
        name='Unit Circle', showlegend=False))
    if len(zz):
        fig.add_trace(go.Scatter(x=zz.real, y=zz.imag, mode='markers', name='Zeros ○',
            marker=dict(symbol='circle-open', size=14, color=C['green'],
                        line=dict(width=2, color=C['green']))))
    if len(zp):
        fig.add_trace(go.Scatter(x=zp.real, y=zp.imag, mode='markers', name='Poles ×',
            marker=dict(symbol='x', size=14, color=C['red'],
                        line=dict(width=2.5, color=C['red']))))
    layout = base_layout('POLE-ZERO MAP (Z-Plane)', height=340)
    layout['xaxis']['title'] = 'Real'
    layout['yaxis']['title'] = 'Imaginary'
    layout['xaxis']['scaleanchor'] = 'y'
    layout['xaxis']['range'] = [-1.6, 1.6]
    layout['yaxis']['range'] = [-1.6, 1.6]
    fig.update_layout(**layout)
    return fig


def plot_psd(original, noisy, filtered, fs):
    fig = go.Figure()
    for label, sig, col in [('Original', original, C['green']),
                              ('Noisy', noisy, C['orange']),
                              ('Filtered', filtered, C['blue'])]:
        f, Pxx = scipy_signal.welch(sig, fs=fs, nperseg=256)
        fig.add_trace(go.Scatter(x=f, y=10*np.log10(Pxx+1e-12), name=label,
            line=dict(color=col, width=1.5), mode='lines'))
    layout = base_layout('POWER SPECTRAL DENSITY (dB/Hz)', height=300)
    layout['xaxis']['title'] = 'Frequency (Hz)'
    layout['yaxis']['title'] = 'PSD (dB/Hz)'
    fig.update_layout(**layout)
    return fig


def plot_spectrogram(x, fs, title='Spectrogram'):
    f, t_s, Sxx = scipy_signal.spectrogram(x, fs=fs, nperseg=64, noverlap=48)
    Sxx_db = 10 * np.log10(Sxx + 1e-12)
    fig = go.Figure(go.Heatmap(x=t_s*1000, y=f, z=Sxx_db,
        colorscale=[[0,'#0a0a0a'],[0.3,'#0d2d1a'],[0.55,'#007a3e'],
                    [0.75,'#00cc70'],[0.9,'#00ff8c'],[1,'#ffffff']],
        colorbar=dict(tickfont=dict(family='Share Tech Mono', size=8, color='#444'),
                      title=dict(text='dB', font=dict(size=8, color='#444')), thickness=8)))
    layout = base_layout(title, height=260)
    layout['xaxis']['title'] = 'Time (ms)'
    layout['yaxis']['title'] = 'Frequency (Hz)'
    fig.update_layout(**layout)
    return fig


def plot_group_delay(b, a, fs, cutoff):
    w_gd, gd = scipy_signal.group_delay((b, a), w=2048, fs=fs)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=w_gd, y=gd, name='Group Delay',
        line=dict(color=C['yellow'], width=1.5),
        fill='tozeroy', fillcolor=C['yellow_fill'], mode='lines'))
    fig.add_vline(x=cutoff, line=dict(color='rgba(255,110,0,0.4)', width=1.5, dash='dash'))
    layout = base_layout('GROUP DELAY', height=220)
    layout['xaxis']['title'] = 'Frequency (Hz)'
    layout['yaxis']['title'] = 'Samples'
    fig.update_layout(**layout)
    return fig


# ═══════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ═══════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown(
        '<div class="main-title" style="font-size:1.05rem;letter-spacing:0.18em;">📡 SIGNAL<br>SIMULATOR</div>'
        '<div class="main-subtitle">Signal Filtering System</div>', unsafe_allow_html=True)
    st.markdown('---')

    st.markdown('<div class="section-header">⚡ Transmitter</div>', unsafe_allow_html=True)
    sig_type = st.selectbox('Signal Type',
        ['Sine Wave', 'Square Wave', 'Sawtooth', 'Triangle', 'AM Signal', 'FM Signal'])
    sig_freq = st.slider('Signal Frequency (Hz)', 10, 500, 100, 5)

    st.markdown('<div class="section-header" style="margin-top:1rem;">📡 Channel Noise</div>',
                unsafe_allow_html=True)
    noise_type = st.selectbox('Noise Type',
        ['Gaussian (AWGN)', 'White Noise', 'Impulse', 'Pink (1/f)', 'Interference (Tone)'])
    noise_level = st.slider('Noise Level', 0.0, 2.0, 0.5, 0.05)

    st.markdown('<div class="section-header" style="margin-top:1rem;">🔧 Digital Filter</div>',
                unsafe_allow_html=True)
    filter_type = st.selectbox('Filter Type',
        ['Low-Pass', 'High-Pass', 'Band-Pass', 'Notch',
         'Chebyshev I', 'Chebyshev II', 'Elliptic', 'Bessel'])
    cutoff_freq = st.slider('Cutoff Frequency (Hz)', 10, 900, 200, 10)
    filter_order = st.slider('Filter Order', 1, 8, 4, 1)
    bandwidth = None
    if filter_type in ('Band-Pass', 'Notch'):
        bandwidth = st.slider('Bandwidth (Hz)', 5, 200, 50, 5)

    st.markdown('<div class="section-header" style="margin-top:1rem;">⚙️ System</div>',
                unsafe_allow_html=True)
    fs = st.select_slider('Sample Rate (Hz)', options=[1000, 2000, 4000, 8000], value=2000)
    duration = st.select_slider('Duration (s)', options=[0.25, 0.5, 1.0], value=0.5)

    st.markdown('---')

# ═══════════════════════════════════════════════════════════════════════════
# DSP PIPELINE
# ═══════════════════════════════════════════════════════════════════════════
t, original = generate_signal(sig_type, sig_freq, fs=fs, duration=duration)
noisy, noise = add_noise(original, noise_type, noise_level, fs=fs)

filter_ok, filter_err = True, ''
try:
    b, a = design_filter(filter_type, cutoff_freq, filter_order, fs=fs, bandwidth=bandwidth)
    filtered = apply_filter(noisy, b, a)
except Exception as e:
    filtered = noisy.copy()
    filter_ok, filter_err = False, str(e)
    b, a = np.array([1.0]), np.array([1.0])

snr_in  = calculate_snr(original, noisy)
snr_out = calculate_snr(original, filtered)
snr_imp = snr_out - snr_in
noise_red = 100 * (1 - np.std(filtered - original) / (np.std(noisy - original) + 1e-12))
thd_orig  = calculate_thd(original, fs)
thd_filt  = calculate_thd(filtered, fs)

freqs_o, mag_o, _, a0_o, an_o, bn_o = fourier_analysis(original, fs)
freqs_n, mag_n, _, _, _, _           = fourier_analysis(noisy, fs)
freqs_f, mag_f, _, _, _, _           = fourier_analysis(filtered, fs)

# ═══════════════════════════════════════════════════════════════════════════
# MAIN PANEL
# ═══════════════════════════════════════════════════════════════════════════
st.markdown(
    '<div class="main-title">INTERACTIVE SIGNAL<br>FILTERING SIMULATOR</div>'
    '<div class="main-subtitle" style="margin-bottom:.6rem;">'
    'Digital Signal Processing · Mobile Communication Systems</div>',
    unsafe_allow_html=True)

st.markdown(
    '<div style="margin:.4rem 0 .8rem;line-height:2.6;">'
    '<span class="pipeline-step">⚡ Transmitter</span><span class="pipeline-arrow">→</span>'
    '<span class="pipeline-step">📡 Channel</span><span class="pipeline-arrow">→</span>'
    '<span class="pipeline-step">🔬 Fourier Analysis</span><span class="pipeline-arrow">→</span>'
    '<span class="pipeline-step">🔧 Z-Transform Filter</span><span class="pipeline-arrow">→</span>'
    '<span class="pipeline-step">✅ Receiver</span></div>',
    unsafe_allow_html=True)

# Metrics row
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("SNR Input",       f"{snr_in:.1f} dB")
c2.metric("SNR Output",      f"{snr_out:.1f} dB",   delta=f"+{snr_imp:.1f} dB")
c3.metric("Noise Reduction", f"{noise_red:.1f}%")
c4.metric("THD Original",    f"{thd_orig:.1f}%")
c5.metric("THD Filtered",    f"{thd_filt:.1f}%",    delta=f"{thd_filt-thd_orig:.1f}%")

st.markdown('---')

tab1, tab2, tab3, tab4 = st.tabs([
    '📈 WAVEFORMS', '🔬 FOURIER ANALYSIS',
    '🔧 FILTER DESIGN', '📊 SPECTRAL'])

# ── Tab 1: Waveforms ─────────────────────────────────────────────────────
with tab1:
    st.markdown('<div class="section-header">Signal Waveforms — Original · Noisy · Filtered</div>',
                unsafe_allow_html=True)
    if not filter_ok:
        st.error(f"Filter error: {filter_err}")

    st.plotly_chart(plot_three_waveforms(t, original, noisy, filtered),
                    use_container_width=True, config={'displayModeBar': False})

    col1, col2 = st.columns([3, 2])
    with col1:
        st.plotly_chart(plot_overlay(t, original, noisy, filtered),
                        use_container_width=True, config={'displayModeBar': False})
    with col2:
        st.plotly_chart(plot_noise(t, noise),
                        use_container_width=True, config={'displayModeBar': False})

# ── Tab 2: Fourier Analysis ───────────────────────────────────────────────
with tab2:
    st.markdown(
        '<div class="section-header">MODULE 1 — Fourier Series Analysis'
        '<span class="mod-badge">f(x)=a₀/2+Σ[aₙcos+bₙsin]</span></div>',
        unsafe_allow_html=True)

    st.plotly_chart(plot_spectrum_panels(freqs_o, mag_o, freqs_n, mag_n, freqs_f, mag_f),
                    use_container_width=True, config={'displayModeBar': False})

    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(plot_fourier_coeffs(original, fs, '— Original'),
                        use_container_width=True, config={'displayModeBar': False})
    with col2:
        st.plotly_chart(plot_fourier_coeffs(filtered, fs, '— Filtered'),
                        use_container_width=True, config={'displayModeBar': False})

# ── Tab 3: Filter Design ──────────────────────────────────────────────────
with tab3:
    st.markdown(
        '<div class="section-header">MODULE 2 — Z-Transform Digital Filter'
        '<span class="mod-badge">H(z)=Y(z)/X(z)</span></div>',
        unsafe_allow_html=True)
    if not filter_ok:
        st.error(f"Filter design error: {filter_err}")
    else:
        col1, col2 = st.columns([3, 2])
        with col1:
            st.plotly_chart(plot_filter_response(b, a, fs, cutoff_freq, filter_type),
                            use_container_width=True, config={'displayModeBar': False})
        with col2:
            st.plotly_chart(plot_pole_zero(b, a),
                            use_container_width=True, config={'displayModeBar': False})

        col1, col2 = st.columns(2)
        with col1:
            st.markdown('<div class="section-header">Numerator b[k]</div>',
                        unsafe_allow_html=True)
            st.code(" | ".join([f"{v:.5f}" for v in b[:8]]), language=None)
        with col2:
            st.markdown('<div class="section-header">Denominator a[k]</div>',
                        unsafe_allow_html=True)
            st.code(" | ".join([f"{v:.5f}" for v in a[:8]]), language=None)

        st.plotly_chart(plot_group_delay(b, a, fs, cutoff_freq),
                        use_container_width=True, config={'displayModeBar': False})

# ── Tab 4: Spectral ───────────────────────────────────────────────────────
with tab4:
    st.markdown('<div class="section-header">Spectral & Power Analysis</div>',
                unsafe_allow_html=True)

    st.plotly_chart(plot_psd(original, noisy, filtered, fs),
                    use_container_width=True, config={'displayModeBar': False})

    col1, col2 = st.columns(2)
    with col1:
        st.markdown('<div class="section-header">Noisy Signal — Spectrogram</div>',
                    unsafe_allow_html=True)
        st.plotly_chart(plot_spectrogram(noisy, fs, 'SPECTROGRAM — Noisy'),
                        use_container_width=True, config={'displayModeBar': False})
    with col2:
        st.markdown('<div class="section-header">Filtered Signal — Spectrogram</div>',
                    unsafe_allow_html=True)
        st.plotly_chart(plot_spectrogram(filtered, fs, 'SPECTROGRAM — Filtered'),
                        use_container_width=True, config={'displayModeBar': False})

    # Cumulative power
    fig = go.Figure()
    for label, mag, col in [('Original', mag_o, C['green']),
                              ('Noisy', mag_n, C['orange']),
                              ('Filtered', mag_f, C['blue'])]:
        cum = np.cumsum(mag**2) / (np.sum(mag**2) + 1e-12)
        fig.add_trace(go.Scatter(x=freqs_o, y=cum*100, name=label,
            line=dict(color=col, width=1.5), mode='lines'))
    layout = base_layout('CUMULATIVE POWER DISTRIBUTION (%)', height=260)
    layout['xaxis']['title'] = 'Frequency (Hz)'
    layout['yaxis']['title'] = 'Cumulative Power (%)'
    fig.update_layout(**layout)
    st.plotly_chart(fig, use_container_width=True, config={'displayModeBar': False})


# Footer
st.markdown('---')
st.markdown(
    '<div style="font-family:Share Tech Mono,monospace;font-size:.62rem;color:#222;'
    'text-align:center;letter-spacing:.15em;">'
    'SIGNAL SIMULATOR · MODULE 1: FOURIER SERIES · MODULE 2: Z-TRANSFORM · '
    'SCIPY · NUMPY · PLOTLY · STREAMLIT</div>',
    unsafe_allow_html=True)