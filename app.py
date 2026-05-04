import streamlit as st
import pandas as pd
import sqlite3
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import datetime

# -----------------------
# CONFIG APP
# -----------------------
st.set_page_config(page_title="🎣 App de Pesca IA", layout="wide")
st.title("🎣 App de Pesca Inteligente")

# -----------------------
# BASE DE DATOS
# -----------------------
conn = sqlite3.connect("pesca.db", check_same_thread=False)
c = conn.cursor()

c.execute("""
CREATE TABLE IF NOT EXISTS capturas (
    lugar TEXT,
    especie TEXT,
    peso REAL,
    fecha TEXT,
    hora INTEGER
)
""")

c.execute("""
CREATE TABLE IF NOT EXISTS comentarios (
    nombre TEXT,
    comentario TEXT,
    fecha TEXT
)
""")

conn.commit()

# -----------------------
# MENÚ
# -----------------------
menu = st.sidebar.selectbox("Menú", [
    "📋 Registro",
    "📊 Análisis",
    "🤖 IA",
    "💬 Comunidad"
])

# -----------------------
# 📋 REGISTRO
# -----------------------
if menu == "📋 Registro":
    st.header("Registrar captura")

    with st.form("form"):
        lugar = st.text_input("Lugar")
        especie = st.text_input("Especie")
        peso = st.number_input("Peso (kg)", 0.0)
        fecha = st.date_input("Fecha")
        hora = st.slider("Hora", 0, 23, 8)

        ok = st.form_submit_button("Guardar")

    if ok:
        c.execute("INSERT INTO capturas VALUES (?,?,?,?,?)",
                  (lugar, especie, peso, str(fecha), hora))
        conn.commit()
        st.success("Guardado ✔")

    df = pd.read_sql("SELECT * FROM capturas", conn)
    st.dataframe(df)

# -----------------------
# 📊 ANÁLISIS
# -----------------------
elif menu == "📊 Análisis":
    st.header("Análisis de capturas")

    df = pd.read_sql("SELECT * FROM capturas", conn)

    if df.empty:
        st.warning("No hay datos aún")
    else:
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Peso por especie")
            st.bar_chart(df.groupby("especie")["peso"].sum())

        with col2:
            st.subheader("Capturas por lugar")
            st.bar_chart(df["lugar"].value_counts())

# -----------------------
# 🤖 IA
# -----------------------
elif menu == "🤖 IA":
    st.header("IA de predicción de capturas")

    df = pd.read_sql("SELECT * FROM capturas", conn)

    if len(df) < 5:
        st.warning("Necesitas al menos 5 capturas para entrenar la IA")
    else:
        le_lugar = LabelEncoder()
        le_especie = LabelEncoder()

        df["lugar_enc"] = le_lugar.fit_transform(df["lugar"])
        df["especie_enc"] = le_especie.fit_transform(df["especie"])

        X = df[["lugar_enc", "hora"]]
        y = df["especie_enc"]

        model = RandomForestClassifier()
        model.fit(X, y)

        st.success("IA lista ✔")

        lugar = st.selectbox("Lugar", df["lugar"].unique())
        hora = st.slider("Hora", 0, 23, 8)

        pred = model.predict([[le_lugar.transform([lugar])[0], hora]])
        especie = le_especie.inverse_transform(pred)[0]

        st.success(f"🎯 Probable captura: {especie}")

# -----------------------
# 💬 COMUNIDAD
# -----------------------
elif menu == "💬 Comunidad":
    st.header("Comentarios de pescadores")

    nombre = st.text_input("Nombre")
    comentario = st.text_area("Comentario")

    if st.button("Publicar"):
        if comentario:
            c.execute("INSERT INTO comentarios VALUES (?,?,?)",
                      (nombre, comentario, str(datetime.datetime.now())))
            conn.commit()
            st.success("Publicado ✔")

    st.subheader("Comentarios")

    comentarios = pd.read_sql(
        "SELECT * FROM comentarios ORDER BY fecha DESC", conn
    )

    for _, row in comentarios.iterrows():
        st.write(f"**{row['nombre']}** - {row['fecha']}")
        st.write(row["comentario"])
        st.markdown("---")
