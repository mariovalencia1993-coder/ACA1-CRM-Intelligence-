from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="CRM Intelligence | ACA 1", layout="wide")
BASE = Path(__file__).resolve().parent
@st.cache_resource
def cargar_modelos():
    return joblib.load(BASE / "modelos.joblib")
try:
    b = cargar_modelos()
    metricas = pd.read_csv(BASE / "metricas.csv")
    perfiles = pd.read_csv(BASE / "perfiles_clientes.csv", dtype={"IdCliente": str})
except Exception as e:
    st.error(f"No se pudieron cargar los artefactos: {e}")
    st.stop()

variables = b["variables"]
modelo = st.sidebar.selectbox("Modelo predictivo", list(b["modelos"]), index=list(b["modelos"]).index(b["ganador"]))
m = b["modelos"][modelo]
umbral = b["umbrales"][modelo]
st.title("CRM Intelligence")
st.caption("CUN · ACA 1 | UCI Online Retail II · Riesgo de no recompra en los siguientes 90 días")
st.info("Datos de 2009–2011. Una puntuación de riesgo no demuestra abandono definitivo. La app no estima pérdidas futuras ni causalidad.")

def predecir(x):
    pos = list(m.classes_).index(1)
    return m.predict_proba(x[variables])[:, pos]

r = perfiles.copy()
r["Riesgo"] = predecir(r)
r["Alerta"] = r["Riesgo"] >= umbral
r["Nivel_Riesgo"] = pd.cut(r.Riesgo, [-np.inf,.25,.5,.75,np.inf], right=False, labels=["Bajo","Medio","Alto","Crítico"])
r["Valor_Cliente"] = np.select([r.Monetario>b["terciles"][1], r.Monetario>b["terciles"][0]], ["Alto","Medio"], default="Bajo")
col1,col2,col3 = st.columns(3)
col1.metric("Clientes analizados", f"{len(r):,}")
col2.metric("Alertas (umbral validado)", f"{r.Alerta.sum():,}")
col3.metric("Compras históricas de alertados", f"£{r.loc[r.Alerta,'Monetario'].sum():,.0f}")
st.caption(f"Corte histórico de scoring: {b['fecha_scoring']}. Importe bruto en GBP, últimos 180 días. Umbral de {umbral:.0%}.")
t1,t2,t3 = st.tabs(["Simulación individual","Comparación de modelos","Priorización CRM"])
with t1:
    st.subheader("Simular un perfil de compra (180 días)")
    cliente = st.selectbox("Cliente histórico de referencia", r.IdCliente.tolist())
    p = r.loc[r.IdCliente.eq(cliente)].iloc[0]
    a,c = st.columns(2)
    with a:
        rec = st.number_input("Recencia (días)", min_value=0, max_value=179, value=int(p.Recencia), key=f"rec{cliente}")
        fre = st.number_input("Frecuencia (facturas)", min_value=1, value=int(p.Frecuencia), key=f"fre{cliente}")
        mon = st.number_input("Monetario (GBP)", min_value=0.0, value=float(p.Monetario), key=f"mon{cliente}")
    with c:
        div = st.number_input("Productos distintos", min_value=1, value=int(p.DiversidadProductos), key=f"div{cliente}")
        vol = st.number_input("Unidades compradas", min_value=1, value=int(p.VolumenTotal), key=f"vol{cliente}")
        st.metric("Ticket promedio (GBP)", f"£{mon/fre:,.2f}")
    if div>vol or fre>vol:
        st.warning("Verifica que el número de productos y facturas sea compatible con las unidades compradas.")
    else:
        x = pd.DataFrame([dict(Recencia=rec,Frecuencia=fre,Monetario=mon,TicketPromedio=mon/fre,DiversidadProductos=div,VolumenTotal=vol)])
        prob = float(predecir(x)[0])
        st.metric("Riesgo estimado de no recompra", f"{prob:.1%}")
        st.progress(prob)
        if prob >= umbral:
            st.warning("Alerta de seguimiento: validar causa de inactividad y priorizar según valor comercial.")
        else:
            st.success("Sin alerta según el umbral seleccionado. Mantener seguimiento.")
        st.caption("Puntuación predictiva no necesariamente calibrada. No equivale a una probabilidad causal de pérdida.")
with t2:
    st.subheader("Evaluación temporal de los tres modelos")
    st.write("Modelo recomendado por ROC-AUC de validación:", b["ganador"])
    st.dataframe(metricas.round(4), hide_index=True, use_container_width=True)
    st.bar_chart(metricas.set_index("Modelo")[["Precision","Recall","F1","ROC_AUC","AP"]])
    fila=metricas.loc[metricas.Modelo.eq(modelo)].iloc[0]
    st.dataframe(pd.DataFrame([[int(fila.TN),int(fila.FP)],[int(fila.FN),int(fila.TP)]],index=["Real compra","Real no compra"],columns=["Predice compra","Predice no compra"]))
    st.caption("Los hiperparámetros y umbrales se fijaron usando validación; la prueba se mantuvo separada.")
with t3:
    st.subheader("Ranking y matriz de valor comercial")
    st.dataframe(pd.crosstab(r.Nivel_Riesgo, r.Valor_Cliente),use_container_width=True)
    only = st.checkbox("Solo perfiles con alerta")
    data = r.loc[r.Alerta].copy() if only else r.copy()
    data = data.sort_values("Riesgo", ascending=False)
    st.dataframe(data[["IdCliente","Recencia","Frecuencia","Monetario","Riesgo","Nivel_Riesgo","Valor_Cliente","Alerta"]], hide_index=True, use_container_width=True)
    st.download_button("Descargar ranking",data.to_csv(index=False).encode("utf-8"),"ranking_crm.csv","text/csv")
    st.caption("Los niveles 25%, 50% y 75% son categorías descriptivas; el umbral de alerta procede de validación.")
