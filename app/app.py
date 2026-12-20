import os
from concurrent.futures import ThreadPoolExecutor
from datetime import date

import altair as alt
import pandas as pd
import requests
import streamlit as st

st.set_page_config(page_title="Metro Interstate Traffic", page_icon="🛣️", layout="wide")

DEFAULT_API = os.getenv("API_URL", "http://127.0.0.1:8000")
MAX_VOLUME = 7300  # roughly the busiest hour in the training data

HOLIDAYS = [
    "None", "Columbus Day", "Veterans Day", "Thanksgiving Day", "Christmas Day",
    "New Years Day", "Washington's Birthday", "Memorial Day", "Independence Day",
    "State Fair", "Labor Day", "Martin Luther King Jr Day",
]

# Must match the category values the model was trained on.
WEATHER = {
    "Clear": ["sky is clear"],
    "Clouds": ["few clouds", "scattered clouds", "broken clouds", "overcast clouds"],
    "Drizzle": ["light intensity drizzle", "drizzle", "heavy intensity drizzle", "shower drizzle"],
    "Fog": ["fog"],
    "Haze": ["haze"],
    "Mist": ["mist"],
    "Rain": [
        "light rain", "moderate rain", "heavy intensity rain", "very heavy rain",
        "proximity shower rain", "light intensity shower rain", "shower rain", "freezing rain",
    ],
    "Smoke": ["smoke"],
    "Snow": [
        "light snow", "snow", "heavy snow", "sleet", "light shower snow",
        "shower snow", "light rain and snow", "rain and snow",
    ],
    "Squall": ["squall"],
    "Thunderstorm": [
        "thunderstorm", "proximity thunderstorm", "thunderstorm with light rain",
        "thunderstorm with rain", "thunderstorm with heavy rain", "heavy thunderstorm",
        "thunderstorm with light drizzle", "thunderstorm with drizzle",
        "proximity thunderstorm with rain", "proximity thunderstorm with drizzle",
    ],
}
WEATHER_ICON = {
    "Clear": "☀️", "Clouds": "☁️", "Drizzle": "🌦️", "Fog": "🌫️", "Haze": "🌫️", "Mist": "🌫️",
    "Rain": "🌧️", "Smoke": "💨", "Snow": "❄️", "Squall": "🌬️", "Thunderstorm": "⛈️",
}

LEVELS = [
    (1500, "Light", "#5FBF73"),
    (3500, "Moderate", "#F3B61F"),
    (5500, "Heavy", "#F08A24"),
    (float("inf"), "Severe", "#E5484D"),
]

SHIELD = (
    '<svg class="shield" viewBox="0 0 64 72" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Interstate 94">'
    '<path d="M32 2C44 2 52 6 62 6C62 40 56 60 32 70C8 60 2 40 2 6C12 6 20 2 32 2Z" fill="#fff"/>'
    '<path d="M32 5C43 5 50 8 58.5 9L58.5 22L5.5 22L5.5 9C14 8 21 5 32 5Z" fill="#C8102E"/>'
    '<path d="M5.5 22L58.5 22C57.5 42 51 57 32 65C13 57 6.5 42 5.5 22Z" fill="#1F4E9C"/>'
    '<text x="32" y="49" text-anchor="middle" font-family="Barlow Condensed, sans-serif" '
    'font-weight="700" font-size="27" fill="#fff">94</text></svg>'
)

CSS = """
@import url('https://fonts.googleapis.com/css2?family=Barlow+Condensed:wght@600;700&family=Barlow:wght@400;500;600&display=swap');

:root{
  --concrete:#E8E5DE; --panel:#F6F4EF; --ink:#1D2326; --muted:#5B6469;
  --sign:#0C5A3C; --sign-deep:#08422C; --line:#F3B61F; --asphalt:#2A2F33;
}
html, body, .stApp, [data-testid="stAppViewContainer"]{
  background:var(--concrete); color:var(--ink); font-family:'Barlow', sans-serif;
}
#MainMenu, footer{visibility:hidden;}
header[data-testid="stHeader"]{background:transparent;}
.block-container{max-width:1200px; padding-top:1.8rem; padding-bottom:3rem;}

/* Highway sign, used for the header and the result */
.sign{background:var(--sign); border-radius:22px; padding:7px; color:#fff;
  box-shadow:0 10px 0 -4px var(--sign-deep);}
.sign-inner{border:3px solid #fff; border-radius:16px; padding:1.5rem 1.9rem;}

.hero-row{display:flex; align-items:center; gap:1.4rem;}
.shield{width:76px; height:auto; flex:none; filter:drop-shadow(0 3px 0 rgba(0,0,0,.25));}
.hero-title{font-family:'Barlow Condensed', sans-serif; font-weight:700; font-size:3.5rem;
  line-height:1; margin:0; padding:0; color:#fff;}
.hero-sub{font-size:1.1rem; margin:.6rem 0 0; opacity:.92; max-width:56ch;}

/* Road strip with lane marking */
.road{position:relative; height:16px; background:var(--asphalt); border-radius:8px; margin:1.1rem 0 1.6rem;}
.road::after{content:""; position:absolute; left:14px; right:14px; top:50%; height:3px; transform:translateY(-50%);
  background:repeating-linear-gradient(90deg, var(--line) 0 30px, transparent 30px 56px);}

/* Result sign */
.sign-top{display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:1rem;}
.sign-label{font-weight:600; font-size:1.05rem; opacity:.9;}
.sign-number{font-family:'Barlow Condensed', sans-serif; font-weight:700; font-size:6.4rem; line-height:1; margin:.15rem 0 0;}
.sign-number.idle{opacity:.4;}
.sign-unit{font-size:1.1rem; opacity:.92;}
.gauge{width:240px; max-width:100%;}
.gauge svg{width:100%; height:auto; display:block;}
.badge{display:inline-flex; align-items:center; gap:.5rem; background:#fff; color:var(--ink);
  font-weight:600; border-radius:999px; padding:.3rem .95rem; margin-top:.9rem;}
.badge i{width:.7rem; height:.7rem; border-radius:50%; display:inline-block;}
.sign-note{margin-top:1rem; font-size:1rem; opacity:.92;}
.tiles{display:grid; grid-template-columns:repeat(3, 1fr); gap:.7rem; margin-top:1.2rem;}
.tile{border:2px solid rgba(255,255,255,.5); border-radius:12px; padding:.65rem .85rem;}
.tile-label{font-size:.9rem; opacity:.85;}
.tile-value{font-family:'Barlow Condensed', sans-serif; font-weight:700; font-size:2rem; line-height:1.1;}
.tile-sub{font-size:.85rem; opacity:.85;}

/* Input panels */
[data-testid="stVerticalBlockBorderWrapper"]{
  background:var(--panel); border:2px solid var(--ink); border-radius:18px;
  box-shadow:0 6px 0 -2px var(--ink);
}
.group{font-family:'Barlow Condensed', sans-serif; font-weight:700; font-size:1.7rem;
  border-left:6px solid var(--line); padding-left:.7rem; margin:.1rem 0 .9rem;}
[data-testid="stWidgetLabel"] p{font-weight:600; color:var(--ink);}

/* Primary action */
.stButton > button{
  width:100%; background:var(--line); color:var(--ink); border:2px solid var(--ink);
  border-radius:14px; padding:.65rem 1rem; box-shadow:0 5px 0 0 var(--ink);
  transition:transform .08s ease, box-shadow .08s ease, background .15s ease;
}
.stButton > button p{font-family:'Barlow Condensed', sans-serif; font-weight:700; font-size:1.7rem; margin:0;}
.stButton > button:hover{background:#FFC93A; border-color:var(--ink); color:var(--ink);}
.stButton > button:active{transform:translateY(4px); box-shadow:0 1px 0 0 var(--ink);}
.stButton > button:focus-visible{outline:3px solid var(--sign); outline-offset:3px;}

/* Chart legend */
.legend{display:flex; flex-wrap:wrap; gap:1.1rem; font-size:.95rem; color:var(--muted); margin-top:.4rem;}
.legend i{width:.8rem; height:.8rem; border-radius:3px; display:inline-block; margin-right:.4rem; vertical-align:-1px;}

@media (max-width:700px){
  .hero-title{font-size:2.4rem;}
  .shield{width:56px;}
  .sign-number{font-size:4.6rem;}
  .tiles{grid-template-columns:1fr;}
}
"""

st.markdown(f"<style>{CSS}</style>", unsafe_allow_html=True)


def level_for(volume: float):
    for limit, name, color in LEVELS:
        if volume < limit:
            return name, color
    return LEVELS[-1][1], LEVELS[-1][2]


def predict(api_url: str, payload: dict) -> float:
    response = requests.post(f"{api_url}/predict", json=payload, timeout=10)
    response.raise_for_status()
    body = response.json()
    # Accept both response key styles.
    value = body.get("predicted_traffic_volume", body.get("predicted traffic volume"))
    if value is None:
        raise ValueError(f"Unexpected API response: {body}")
    return max(0.0, float(value))


ARC = "M20 100 A80 80 0 0 1 180 100"


def gauge_svg(volume=None) -> str:
    parts, start, prev = [], 0.0, 0
    for limit, _name, color in LEVELS:
        top = min(limit, MAX_VOLUME)
        length = (top - prev) / MAX_VOLUME * 100
        parts.append(
            f'<path d="{ARC}" pathLength="100" fill="none" stroke="{color}" stroke-width="16" '
            f'stroke-dasharray="{length - 0.8:.2f} {100 - length + 0.8:.2f}" '
            f'stroke-dashoffset="{-start - 0.4:.2f}"/>'
        )
        start += length
        prev = top
    zones = f'<g opacity="{1 if volume is not None else .35}">{"".join(parts)}</g>'
    needle = ""
    if volume is not None:
        angle = -90 + min(volume / MAX_VOLUME, 1) * 180
        needle = (
            f'<g transform="rotate({angle:.1f} 100 100)">'
            '<line x1="100" y1="100" x2="100" y2="32" stroke="#fff" stroke-width="5" stroke-linecap="round"/></g>'
            '<circle cx="100" cy="100" r="9" fill="#fff"/><circle cx="100" cy="100" r="3.5" fill="#0C5A3C"/>'
        )
    return f'<svg viewBox="0 0 200 112" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">{zones}{needle}</svg>'


def result_sign(result) -> str:
    if result is None:
        main = (
            '<div class="sign-label">Expected traffic volume</div>'
            '<div class="sign-number idle">&ndash;</div>'
            '<div class="sign-unit">Set the conditions, then press Predict.</div>'
        )
        return (
            '<div class="sign"><div class="sign-inner"><div class="sign-top">'
            f'<div>{main}</div><div class="gauge">{gauge_svg()}</div></div></div></div>'
        )

    volume = result["volume"]
    curve = result["curve"]
    name, color = level_for(volume)
    peak, low = max(curve), min(curve)
    peak_h, low_h = curve.index(peak), curve.index(low)
    avg = sum(curve) / len(curve)

    main = (
        '<div class="sign-label">Expected traffic volume</div>'
        f'<div class="sign-number">{round(volume):,}</div>'
        '<div class="sign-unit">vehicles per hour</div>'
        f'<div class="badge"><i style="background:{color}"></i>{name} traffic</div>'
    )
    tiles = (
        '<div class="tiles">'
        f'<div class="tile"><div class="tile-label">Busiest hour</div><div class="tile-value">{round(peak):,}</div><div class="tile-sub">at {peak_h}:00</div></div>'
        f'<div class="tile"><div class="tile-label">Quietest hour</div><div class="tile-value">{round(low):,}</div><div class="tile-sub">at {low_h}:00</div></div>'
        f'<div class="tile"><div class="tile-label">Daily average</div><div class="tile-value">{round(avg):,}</div><div class="tile-sub">vehicles per hour</div></div>'
        "</div>"
    )
    return (
        '<div class="sign"><div class="sign-inner"><div class="sign-top">'
        f'<div>{main}</div><div class="gauge">{gauge_svg(volume)}</div></div>'
        f'<div class="sign-note">{result["summary"]}</div>{tiles}</div></div>'
    )


def day_chart(curve: list, hour: int):
    df = pd.DataFrame({"hour": range(24), "volume": curve})
    df["color"] = df["volume"].apply(lambda v: level_for(v)[1])
    df["level"] = df["volume"].apply(lambda v: level_for(v)[0])
    df["sel"] = df["hour"] == hour
    return (
        alt.Chart(df)
        .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
        .encode(
            x=alt.X(
                "hour:O",
                title="Hour of day",
                axis=alt.Axis(labelAngle=0, labelExpr="datum.value % 4 == 0 ? datum.value + ':00' : ''", ticks=False),
            ),
            y=alt.Y("volume:Q", title="Vehicles per hour", scale=alt.Scale(domainMin=0)),
            color=alt.Color("color:N", scale=None),
            stroke=alt.value("#1D2326"),
            strokeWidth=alt.condition("datum.sel", alt.value(3), alt.value(0)),
            opacity=alt.condition("datum.sel", alt.value(1), alt.value(0.8)),
            tooltip=[
                alt.Tooltip("hour:O", title="Hour"),
                alt.Tooltip("volume:Q", title="Vehicles per hour", format=",.0f"),
                alt.Tooltip("level:N", title="Traffic"),
            ],
        )
        .properties(height=270, width="container")
        .configure(background="transparent")
        .configure_view(strokeWidth=0)
        .configure_axis(
            labelFont="Barlow", titleFont="Barlow", labelColor="#1D2326", titleColor="#5B6469",
            gridColor="#D6D2C9", domainColor="#1D2326",
        )
    )


# ---------- Sidebar ----------
with st.sidebar:
    st.markdown("### Connection")
    api_url = st.text_input("API address", DEFAULT_API).rstrip("/")
    temp_unit = st.radio(
        "Temperature the model expects",
        ["Kelvin", "Celsius"],
        help="The original dataset stores temperature in Kelvin. Pick Celsius if you trained on converted values.",
    )
    try:
        requests.get(f"{api_url}/", timeout=1.5).raise_for_status()
        st.success("API connected")
    except requests.RequestException:
        st.error("API not reachable. Start it with: py -m uvicorn api:app --reload")

# ---------- Header ----------
st.markdown(
    '<div class="sign"><div class="sign-inner"><div class="hero-row">'
    f"{SHIELD}"
    '<div><h1 class="hero-title">Metro Interstate Traffic</h1>'
    '<p class="hero-sub">Pick the time and the weather. The model estimates how many vehicles an hour the interstate will carry.</p>'
    "</div></div></div></div>"
    '<div class="road"></div>',
    unsafe_allow_html=True,
)

# ---------- Inputs and results ----------
left, right = st.columns([5, 6], gap="large")

with left:
    with st.container(border=True):
        st.markdown('<div class="group">When</div>', unsafe_allow_html=True)
        hour = st.slider("Hour of day", 0, 23, 8, format="%d:00")
        when = st.date_input("Date", value=date.today(), format="YYYY/MM/DD")
        holiday = st.selectbox("Holiday", HOLIDAYS)

    with st.container(border=True):
        icon = WEATHER_ICON.get(st.session_state.get("weather_main", "Clear"), "")
        st.markdown(f'<div class="group">Weather {icon}</div>', unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        temp_c = c1.slider("Temperature (°C)", -30, 40, 12)
        clouds = c2.slider("Cloud cover (%)", 0, 100, 40)
        c3, c4 = st.columns(2)
        rain = c3.slider("Rain in the last hour (mm)", 0.0, 30.0, 0.0, 0.1)
        snow = c4.slider("Snow in the last hour (mm)", 0.0, 1.0, 0.0, 0.01)
        weather_main = st.selectbox("Conditions", list(WEATHER), key="weather_main")
        weather_desc = st.selectbox("Description", WEATHER[weather_main], key=f"desc_{weather_main}")

    go = st.button("Predict traffic volume")

if go:
    payload = {
        "temp": temp_c + 273.15 if temp_unit == "Kelvin" else float(temp_c),
        "rain_1h": float(rain),
        "snow_1h": float(snow),
        "clouds_all": float(clouds),
        "hour": hour,
        "day": when.day,  # day of the month
        "month": when.month,
        "is_weekend": int(when.weekday() >= 5),
        "holiday": holiday,
        "weather_main": weather_main,
        "weather_description": weather_desc,
    }
    try:
        with st.spinner("Asking the model..."):
            payloads = [{**payload, "hour": h} for h in range(24)]
            with ThreadPoolExecutor(max_workers=8) as pool:
                curve = list(pool.map(lambda p: predict(api_url, p), payloads))
        holiday_note = "" if holiday == "None" else f", {holiday}"
        st.session_state.result = {
            "volume": curve[hour],
            "curve": curve,
            "hour": hour,
            "summary": f"{when.strftime('%A')} {when.day}/{when.month} at {hour}:00{holiday_note}, {weather_desc}, {temp_c}°C",
        }
        st.session_state.error = None
    except requests.ConnectionError:
        st.session_state.error = f"Can't reach the API at {api_url}. Start it with: py -m uvicorn api:app --reload"
    except requests.HTTPError as exc:
        status = exc.response.status_code if exc.response is not None else "unknown"
        if status == 500:
            st.session_state.error = (
                "The API crashed while predicting (error 500). "
                "Open the terminal running uvicorn: the traceback there shows the exact line that failed."
            )
        else:
            st.session_state.error = f"The API rejected the request (error {status}): {exc.response.text}"
    except (requests.RequestException, ValueError) as exc:
        st.session_state.error = f"The request failed: {exc}"

result = st.session_state.get("result")
error = st.session_state.get("error")

with right:
    if error:
        st.error(error)
    st.markdown(result_sign(result), unsafe_allow_html=True)
    if result:
        st.write("")
        with st.container(border=True):
            st.markdown('<div class="group">Same conditions, hour by hour</div>', unsafe_allow_html=True)
            st.altair_chart(day_chart(result["curve"], result["hour"]))
            st.markdown(
                '<div class="legend">'
                + "".join(f'<span><i style="background:{c}"></i>{n}</span>' for _l, n, c in LEVELS)
                + "</div>",
                unsafe_allow_html=True,
            )