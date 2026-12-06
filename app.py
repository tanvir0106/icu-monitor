import os
import numpy as np, pandas as pd
import plotly.express as px
from dash import Dash, dcc, html, Input, Output, no_update

VITALS = ["heart_rate", "spo2", "systolic_bp", "diastolic_bp"]

# ---------- synthetic data (same as notebook, seed 42) ----------
rng = np.random.default_rng(42)
WARDS = {"ICU-A": 10, "ICU-B": 9, "ICU-C": 9, "ICU-D": 8}
RECOVERY = {"ICU-A": 6, "ICU-B": 8, "ICU-C": 10, "ICU-D": 12}

pat = pd.DataFrame({"ward": np.repeat(list(WARDS), list(WARDS.values()))})
n = len(pat)
pat["bed_no"] = pat.groupby("ward").cumcount() + 1
pat["patient_id"] = "P" + pd.Series(range(1, n + 1)).astype(str).str.zfill(3)
pat["recovery_days"] = (pat.ward.map(RECOVERY) + rng.normal(0, 1.5, n)).round().clip(lower=2)
pat["length_of_stay"] = (pat.recovery_days - 1 + rng.normal(0, 1, n)).round().clip(lower=1)
pat["hr0"], pat["sp0"], pat["sbp0"] = rng.normal(85, 10, n), rng.normal(96, 1.5, n), rng.normal(120, 12, n)
pat["unstable"] = rng.random(n) < 0.2

df = pat.merge(pd.DataFrame({"hour": range(24)}), how="cross")
m = len(df)
late = df.unstable & (df.hour > 14)
df["heart_rate"] = rng.normal(df.hr0, 5) * np.where(late, 1.6, 1)
df["spo2"] = rng.normal(df.sp0, 1) - np.where(late, 6, 0)
df["systolic_bp"] = rng.normal(df.sbp0, 6)
df["diastolic_bp"] = df.systolic_bp * 0.65 + rng.normal(0, 3, m)
df["timestamp"] = pd.Timestamp("2026-11-01") + pd.to_timedelta(df.hour, unit="h")
df = df.drop(columns=["hr0", "sp0", "sbp0", "unstable"])

df[VITALS] = df[VITALS].mask(rng.random((m, 4)) < 0.04)
df.loc[rng.choice(m, 8, replace=False), "heart_rate"] = rng.choice([300, 0, 250], 8)
df.loc[rng.choice(m, 6, replace=False), "spo2"] = rng.choice([120, 0], 6)
df[VITALS] = df[VITALS].round(1)

# ---------- cleaning ----------
df = df.sort_values(["patient_id", "timestamp"])
limits = pd.DataFrame({"heart_rate": (30, 220), "spo2": (70, 100),
                       "systolic_bp": (60, 220), "diastolic_bp": (30, 130)}, index=["lo", "hi"])
bad = (df[VITALS] < limits.loc["lo"]) | (df[VITALS] > limits.loc["hi"])
df[VITALS] = df[VITALS].mask(bad)
df[VITALS] = df.groupby("patient_id")[VITALS].transform(lambda s: s.interpolate(limit_direction="both"))
df[VITALS] = df[VITALS].fillna(df[VITALS].median())

# ---------- map + charts ----------
COLORS = {"Critical": "#D55E00", "Occupied": "#009E73", "Free": "#BBBBBB"}
ward_list = sorted(WARDS)

def bed_map_data(hour, spo2_thr=92, hr_thr=120, sbp_thr=90):
    beds = pd.MultiIndex.from_product([ward_list, range(1, 11)], names=["ward", "bed_no"]).to_frame(index=False)
    g = beds.merge(df[df.hour == hour], on=["ward", "bed_no"], how="left")
    alert = (g.spo2 < spo2_thr) | (g.heart_rate > hr_thr) | (g.systolic_bp < sbp_thr)
    g["status"] = np.select([g.patient_id.isna(), alert], ["Free", "Critical"], "Occupied")
    g["x"] = (g.bed_no - 1) % 5 + g.ward.map({w: i * 6 for i, w in enumerate(ward_list)})
    g["y"] = -((g.bed_no - 1) // 5)
    g["label"] = "B" + g.bed_no.astype(str)
    return g

def draw_map(g):
    fig = px.scatter(g, x="x", y="y", color="status", text="label", color_discrete_map=COLORS,
                     custom_data=["patient_id"],
                     hover_data={"ward": True, "patient_id": True, "heart_rate": True, "spo2": True,
                                 "systolic_bp": True, "x": False, "y": False, "label": False},
                     height=350, title="ICU Bed Occupancy Map")
    fig.update_traces(marker=dict(symbol="square", size=42), textposition="middle center")
    fig.update_xaxes(visible=False); fig.update_yaxes(visible=False, range=[-1.7, 1.6])
    fig.update_layout(annotations=[dict(x=x, y=1.2, text=f"<b>{w}</b>", showarrow=False)
                                   for w, x in g.groupby("ward").x.mean().items()])
    return fig

def vitals_plot(pid, col, thr):
    p = df[df.patient_id == pid]
    fig = px.line(p, x="timestamp", y=col, markers=True, height=300, title=f"{pid}: {col}")
    fig.add_hline(y=thr, line_dash="dash", line_color="#D55E00", annotation_text=f"alert {thr}")
    return fig

# ---------- dashboard ----------
ids = sorted(df.patient_id.unique())
worst = df[df.hour == 23].nsmallest(1, "spo2").patient_id.iloc[0]
TIP = {"placement": "bottom", "always_visible": True}

def slider(id_, lo, hi, val, label):
    return html.Div([html.Label(label), dcc.Slider(lo, hi, 1, value=val, id=id_, tooltip=TIP)],
                    style={"margin": "10px 0"})

app = Dash(__name__)
server = app.server   # gunicorn uses this

app.layout = html.Div([
    html.H2("ICU Bed & Patient Monitor"),
    html.Div([
        html.Label("Ward"), dcc.Dropdown(ward_list, ward_list, multi=True, id="ward"),
        slider("spo2", 85, 98, 92, "SpO2 alert below (%)"),
        slider("hr", 90, 160, 120, "Heart rate alert above (bpm)"),
        slider("sbp", 70, 110, 90, "Systolic BP alert below (mmHg)"),
        slider("hour", 0, 23, 23, "Hour of day"),
        html.Label("Patient ID (type to search, or click a bed)"),
        dcc.Dropdown(ids, worst, id="patient", clearable=False),
    ], style={"maxWidth": "600px"}),
    html.H3(id="kpi"), html.Div(id="banner"),
    dcc.ConfirmDialog(id="popup"),
    dcc.Graph(id="map"), dcc.Graph(id="hr_chart"), dcc.Graph(id="spo2_chart"),
    html.P("Privacy: only anonymous patient IDs are shown. Data is synthetic.", style={"color": "gray"}),
], style={"padding": "15px", "fontFamily": "sans-serif"})

@app.callback(
    [Output("kpi", "children"), Output("banner", "children"), Output("popup", "displayed"),
     Output("popup", "message"), Output("map", "figure"), Output("hr_chart", "figure"),
     Output("spo2_chart", "figure")],
    [Input("ward", "value"), Input("spo2", "value"), Input("hr", "value"), Input("sbp", "value"),
     Input("hour", "value"), Input("patient", "value")])
def build_views(wards, spo2_thr, hr_thr, sbp_thr, hour, patient):
    g = bed_map_data(hour, spo2_thr, hr_thr, sbp_thr)
    g = g[g.ward.isin(wards or [])]
    occ, crit = int((g.status != "Free").sum()), g[g.status == "Critical"]
    kpi = f"Occupied {occ}/{len(g)} | Free {len(g) - occ} | Critical {len(crit)} | Avg SpO2 {g.spo2.mean():.1f}%"
    names_ = ", ".join(crit.patient_id)
    banner = (html.Div(f"EMERGENCY: {names_} need attention!", style={"background": "#D55E00", "color": "white", "padding": "10px"})
              if len(crit) else html.Div("All patients stable", style={"background": "#009E73", "color": "white", "padding": "10px"}))
    return (kpi, banner, len(crit) > 0, f"EMERGENCY! Critical patients: {names_}",
            draw_map(g), vitals_plot(patient, "heart_rate", hr_thr), vitals_plot(patient, "spo2", spo2_thr))

@app.callback(Output("patient", "value"), Input("map", "clickData"), prevent_initial_call=True)
def pick_patient(click):
    pid = click["points"][0]["customdata"][0]
    return pid if pid in ids else no_update

if __name__ == "__main__":
    app.run(debug=False, host="0.0.0.0", port=int(os.environ.get("PORT", 8050)))
