"""
Dashboard final - INC-2505 Analisis y exploracion de datos
Analisis de la afluencia y la satisfaccion de los usuarios en el centro de informacion
"""
from pathlib import Path

import duckdb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

st.set_page_config(page_title="Afluencia y satisfacción en el centro de información",
                   page_icon="📚", layout="wide")

DATA = Path(__file__).parent / "visitas_biblioteca.csv"
ACENTOS = {"Manana (8-12)": "Mañana (8-12)", "Electronica": "Electrónica",
           "Mecatronica": "Mecatrónica", "Gestion Empresarial": "Gestión Empresarial",
           "Examenes": "Exámenes", "Miercoles": "Miércoles"}


def sql(consulta, **tablas):
    """Ejecuta una consulta SQL con DuckDB sobre DataFrames de pandas y regresa un DataFrame."""
    con = duckdb.connect()
    try:
        for nombre, tabla in tablas.items():
            con.register(nombre, tabla)
        return con.execute(consulta).df()
    finally:
        con.close()


FRANJAS = ["Mañana (8-12)", "Pico (12-15)", "Tarde (15-20)"]
DIAS = ["Lunes", "Martes", "Miércoles", "Jueves", "Viernes"]
VARS_KM = ["duracion_min", "libros_prestados", "uso_pc_min", "consultas_personal"]
COLORES = {"Mesa larga": "#4C72B0", "Voy y vengo": "#DD8452",
           "Sala de cómputo": "#55A868", "Investigadores": "#C44E52"}
ACCIONES = {
    "Mesa larga": "Abrir mesas o salas extra de estudio en semana de exámenes y sugerir "
                  "un tiempo máximo de uso en la hora pico (12 a 15 h).",
    "Voy y vengo": "Habilitar un mostrador de préstamo rápido para que no hagan fila "
                   "ni ocupen lugares de estudio.",
    "Sala de cómputo": "Aumentar las computadoras disponibles y poner un sistema de turnos "
                       "en las semanas de examen.",
    "Investigadores": "Tener personal de apoyo disponible a la hora pico, porque son "
                      "quienes más consultan.",
}


def nombrar_segmentos(perfil):
    """Pone nombre a cada segmento segun su comportamiento (solo si k = 4)."""
    if len(perfil) != 4:
        return {c: f"Segmento {c}" for c in perfil.index}
    libres, nombres = list(perfil.index), {}
    c = perfil.loc[libres, "duracion_min"].idxmin(); nombres[c] = "Voy y vengo"; libres.remove(c)
    c = perfil.loc[libres, "uso_pc_min"].idxmax(); nombres[c] = "Sala de cómputo"; libres.remove(c)
    c = perfil.loc[libres, "consultas_personal"].idxmax(); nombres[c] = "Investigadores"; libres.remove(c)
    nombres[libres[0]] = "Mesa larga"
    return nombres


def prueba_t(a, b):
    """Prueba t de dos muestras con IC 95% (Welch si las varianzas difieren)."""
    welch = stats.levene(a, b).pvalue <= 0.05
    t, p = stats.ttest_ind(a, b, equal_var=not welch)
    n1, n2, v1, v2 = len(a), len(b), a.var(ddof=1), b.var(ddof=1)
    if welch:
        se = np.sqrt(v1 / n1 + v2 / n2)
        gl = (v1 / n1 + v2 / n2) ** 2 / ((v1 / n1) ** 2 / (n1 - 1) + (v2 / n2) ** 2 / (n2 - 1))
    else:
        se = np.sqrt(((n1 - 1) * v1 + (n2 - 1) * v2) / (n1 + n2 - 2) * (1 / n1 + 1 / n2))
        gl = n1 + n2 - 2
    dif = a.mean() - b.mean()
    tc = stats.t.ppf(0.975, gl)
    return {"t": t, "p": p, "gl": gl, "dif": dif, "ic": (dif - tc * se, dif + tc * se)}


@st.cache_data
def preparar():
    # DuckDB lee el CSV y calcula cuartiles y medianas con SQL
    con = duckdb.connect()
    ruta = DATA.as_posix().replace("'", "''")
    con.execute(f"CREATE TABLE visitas AS SELECT * FROM read_csv('{ruta}', header=true, "
                f"types={{'hora_entrada': 'VARCHAR'}})")
    raw = con.execute("SELECT * FROM visitas").df()
    raw["fecha"] = pd.to_datetime(raw["fecha"])
    raw = raw.replace(ACENTOS)
    q1, q3 = con.execute("SELECT quantile_cont(duracion_min, 0.25), "
                         "quantile_cont(duracion_min, 0.75) FROM visitas").fetchone()
    med_sat, med_pc = con.execute("SELECT median(satisfaccion), median(uso_pc_min) "
                                  "FROM visitas").fetchone()
    nul_sat, nul_pc = con.execute("SELECT count(*) - count(satisfaccion), "
                                  "count(*) - count(uso_pc_min) FROM visitas").fetchone()
    con.close()
    lim_inf, lim_sup = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)

    df = raw.copy()
    df["duracion_original"] = raw["duracion_min"]
    df["satisfaccion_real"] = raw["satisfaccion"]            # conserva los nulos reales
    df["satisfaccion"] = df["satisfaccion"].fillna(med_sat)
    df["uso_pc_min"] = df["uso_pc_min"].fillna(med_pc)
    df["duracion_min"] = df["duracion_min"].clip(upper=lim_sup)
    for c in VARS_KM:
        df[c + "_z"] = (df[c] - df[c].mean()) / df[c].std()

    X = df[[c + "_z" for c in VARS_KM]]
    sil = {k: silhouette_score(X, KMeans(n_clusters=k, n_init=10, random_state=42).fit(X).labels_)
           for k in range(2, 9)}
    k_best = max(sil, key=sil.get)
    df["cluster"] = KMeans(n_clusters=k_best, n_init=10, random_state=42).fit(X).labels_
    perfil0 = sql("SELECT cluster, " + ", ".join(f"avg({c}) AS {c}" for c in VARS_KM)
                  + " FROM df GROUP BY cluster ORDER BY cluster", df=df).set_index("cluster")
    nombres = nombrar_segmentos(perfil0)
    df["segmento"] = df["cluster"].map(nombres)
    return {"raw": raw, "df": df, "lim": (lim_inf, lim_sup), "sil": sil, "k": k_best,
            "nulos": {"satisfaccion": nul_sat, "uso_pc_min": nul_pc},
            "mediana_sat": med_sat, "mediana_pc": med_pc}


def mostrar(fig):
    st.pyplot(fig)
    plt.close(fig)


D = preparar()
raw, df, (lim_inf, lim_sup) = D["raw"], D["df"], D["lim"]

# ======================= Encabezado y filtros =======================
st.title("📚 Análisis de la afluencia y la satisfacción de los usuarios en el centro de información")
st.caption("**Afluencia** = cuánta gente llega al centro de información en cada día y horario. "
           "Proyecto final · INC-2505 Análisis y exploración de datos")

st.sidebar.header("🎛️ Filtros")
st.sidebar.caption("Cambian las pestañas **¿Cuándo se llena?** y **Tipos de visitantes**.")
sel_periodo = st.sidebar.multiselect("Periodo", ["Normal", "Exámenes"], default=["Normal", "Exámenes"])
sel_carrera = st.sidebar.multiselect("Carrera", sorted(df["carrera"].unique()),
                                     default=sorted(df["carrera"].unique()))
sel_franja = st.sidebar.multiselect("Horario", FRANJAS, default=FRANJAS)
sel_dia = st.sidebar.multiselect("Día de la semana", DIAS, default=DIAS)

dff = df[df["periodo"].isin(sel_periodo) & df["carrera"].isin(sel_carrera)
         & df["franja"].isin(sel_franja) & df["dia_semana"].isin(sel_dia)]
st.sidebar.metric("Visitas con estos filtros", f"{len(dff)} de {len(df)}")

# ---------- Cifras clave (se usan en varias pestañas) ----------
ex_all = df.loc[df.periodo == "Exámenes", "duracion_min"]
no_all = df.loc[df.periodo == "Normal", "duracion_min"]
T = prueba_t(ex_all, no_all)
real = df.dropna(subset=["satisfaccion_real"])
reg = stats.linregress(real["ocupacion_pct"], real["satisfaccion_real"])
r_pearson = stats.pearsonr(real["ocupacion_pct"], real["satisfaccion_real"])[0]
ocup = sql("SELECT franja, periodo, avg(ocupacion_pct) AS ocupacion FROM df "
           "GROUP BY franja, periodo", df=df).pivot(index="franja", columns="periodo", values="ocupacion")
ocup_pico_ex, ocup_pico_no = ocup.loc["Pico (12-15)", "Exámenes"], ocup.loc["Pico (12-15)", "Normal"]
seg_n = sql("SELECT segmento, 100.0 * count(*) / (SELECT count(*) FROM df) AS pct "
            "FROM df GROUP BY segmento", df=df).set_index("segmento")["pct"]
seg_ex = sql("SELECT segmento, 100.0 * avg(CASE WHEN periodo = 'Exámenes' THEN 1 ELSE 0 END) AS pct "
             "FROM df GROUP BY segmento", df=df).set_index("segmento")["pct"]

tabs = st.tabs(["1 · La situación", "2 · ¿Cuándo se llena?", "3 · Limpieza de datos",
                "4 · La evidencia", "5 · Tipos de visitantes", "6 · Conclusión"])

# ======================= 1. SITUACIÓN Y DATOS =======================
with tabs[0]:
    st.header("La situación")
    st.markdown(
        "En las semanas de examen hay alumnos que llegan al centro de información y **se van porque "
        "ya no alcanzaron mesa**. La pregunta que guía este proyecto es:")
    st.info("**¿En qué horarios, días y periodos conviene reforzar el servicio (mesas, computadoras, "
            "personal) para que los alumnos no se queden sin lugar?**")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Visitas registradas", len(df))
    c2.metric("Carreras", df["carrera"].nunique())
    c3.metric("Semanas de exámenes", 4)
    c4.metric("Periodo", "Ago–Nov 2026")

    st.subheader("Los datos")
    st.markdown("Cada fila es **una visita**. No hay nombres ni matrículas: cada visita tiene un "
                "identificador anónimo.")
    st.table(pd.DataFrame({
        "Variable": ["fecha, dia_semana, hora_entrada", "franja, periodo, carrera",
                     "duracion_min", "libros_prestados, consultas_personal",
                     "uso_pc_min", "ocupacion_pct", "satisfaccion"],
        "Tipo": ["Fecha / hora", "Categórica", "Numérica continua", "Numérica (conteo)",
                 "Numérica continua", "Numérica continua (%)", "Numérica ordinal (1–10)"],
        "Qué mide": ["Cuándo llegó el alumno", "Horario, momento del semestre y carrera",
                     "Cuántos minutos se quedó", "Cuántos libros pidió y cuántas veces consultó al personal",
                     "Minutos usando computadora", "Qué tan llenas estaban las mesas al llegar",
                     "Qué tan satisfecho quedó (encuesta de salida)"]}))
    st.warning("**Fuente:** datos de diseño propio, generados por simulación con parámetros que el autor "
               "observa en su escuela (hora pico de 12 a 15 h, lunes con poca gente, semanas de examen "
               "llenas, visitas de 20 min a 2 h). Se les introdujeron a propósito nulos y salidas no "
               "registradas para practicar la limpieza de datos.")

    st.subheader("Ética y privacidad")
    st.markdown(
        "- **Sin datos personales:** nada de nombres ni matrículas; solo un ID anónimo.\n"
        "- **Riesgo de reidentificación:** una carrera pequeña (como Civil) combinada con fecha y hora "
        "podría señalar a una persona. Por eso los resultados se muestran **agregados**.\n"
        "- **Uso limitado:** los datos sirven solo para mejorar el servicio, no para evaluar o vigilar "
        "a ningún alumno.\n"
        "- **Marco legal:** se sigue el principio de minimización de la Ley Federal de Protección de "
        "Datos Personales en Posesión de los Particulares (LFPDPPP): solo se recoge lo necesario.")
    st.markdown("**¿Por qué sirven estos datos para la pregunta?** Tienen *cuándo* llegó cada alumno, "
                "*cuánto* se quedó, *qué tan lleno* estaba el lugar y *qué tan satisfecho* salió: "
                "justo lo necesario para decidir cuándo y a quién reforzar.")

# ======================= 2. ESTADÍSTICA DESCRIPTIVA =======================
with tabs[1]:
    st.header("¿Cuándo se llena el centro de información?")
    if dff.empty:
        st.warning("Con estos filtros no hay visitas. Amplía la selección en el panel de la izquierda.")
    else:
        x = dff["duracion_original"]
        st.subheader("¿Cuánto tiempo se queda cada alumno?")
        st.caption("Datos sin limpiar, para ver también las salidas no registradas.")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Media", f"{x.mean():.1f} min")
        m2.metric("Mediana", f"{x.median():.1f} min")
        m3.metric("Desviación estándar", f"{x.std():.1f} min")
        m4.metric("Rango", f"{x.max() - x.min():.0f} min")
        anom = dff[(x < lim_inf) | (x > lim_sup)]
        st.markdown(
            f"La **media ({x.mean():.0f}) es mayor que la mediana ({x.median():.0f})** y la desviación es "
            f"muy grande: hay valores extremos. Con la **regla de Tukey** (límite superior de "
            f"{lim_sup:.0f} min) se detectan **{len(anom)} anomalías**: visitas de 4 a 10 horas, que en "
            f"realidad son alumnos que no registraron su salida.")

        g1, g2 = st.columns(2)
        with g1:
            fig, ax = plt.subplots(figsize=(6, 3.6))
            ax.hist(x, bins=30, color="#4C72B0", edgecolor="white")
            ax.axvline(x.mean(), color="red", ls="--", label=f"Media {x.mean():.0f}")
            ax.axvline(x.median(), color="green", ls="--", label=f"Mediana {x.median():.0f}")
            ax.set_title("¿Cuánto dura una visita?")
            ax.set_xlabel("Duración de la visita (minutos)"); ax.set_ylabel("Número de visitas")
            ax.legend(); mostrar(fig)
        with g2:
            fig, ax = plt.subplots(figsize=(6, 3.6))
            ax.boxplot(x)
            ax.axhline(lim_sup, color="orange", ls=":", label=f"Límite de Tukey ({lim_sup:.0f} min)")
            ax.set_title("Diagrama de caja: las anomalías quedan arriba")
            ax.set_ylabel("Duración de la visita (minutos)"); ax.set_xticks([]); ax.legend(); mostrar(fig)

        st.subheader("¿En qué horarios y días hay más gente?")
        h1, h2 = st.columns(2)
        with h1:
            o = sql("SELECT franja, periodo, avg(ocupacion_pct) AS ocupacion FROM dff "
                    "GROUP BY franja, periodo", dff=dff).pivot(
                index="franja", columns="periodo", values="ocupacion").reindex(FRANJAS)
            fig, ax = plt.subplots(figsize=(6, 3.6))
            o.plot(kind="bar", ax=ax, color={"Normal": "#8DA0CB", "Exámenes": "#E15759"}, rot=0)
            ax.axhline(100, color="gray", ls=":")
            ax.set_ylabel("Ocupación promedio de mesas (%)"); ax.set_xlabel("Horario")
            ax.set_title("Ocupación de mesas por horario y periodo"); ax.legend(title="Periodo")
            mostrar(fig)
        with h2:
            v = sql("SELECT dia_semana, count(*) AS n FROM dff GROUP BY dia_semana",
                    dff=dff).set_index("dia_semana")["n"].reindex(DIAS).fillna(0)
            fig, ax = plt.subplots(figsize=(6, 3.6))
            ax.bar(v.index, v.values, color="#4C72B0")
            ax.set_ylabel("Número de visitas"); ax.set_xlabel("Día de la semana")
            ax.set_title("Visitas por día de la semana"); mostrar(fig)

        st.subheader("¿Y por carrera?")
        c = sql(f"SELECT carrera, count(*) AS visitas, avg(duracion_original) AS media, "
                f"median(duracion_original) AS mediana FROM dff "
                f"WHERE duracion_original <= {lim_sup!r} GROUP BY carrera "
                f"ORDER BY visitas DESC, carrera", dff=dff).set_index("carrera").round(1)
        st.dataframe(c.rename(columns={"visitas": "Visitas", "media": "Media (min)",
                                       "mediana": "Mediana (min)"}))
        st.caption("Sin las anomalías de Tukey. Civil tiene pocas visitas, así que sus promedios "
                   "son menos confiables.")
        st.success(f"**Lo que vemos:** en semana de examen, entre 12 y 15 h, las mesas están al "
                   f"**{ocup_pico_ex:.0f}%** (contra {ocup_pico_no:.0f}% en periodo normal). Los lunes "
                   f"es el día más tranquilo. El problema no es que cada visita dure más, sino que "
                   f"llega más gente justo al mismo tiempo.")

# ======================= 3. LIMPIEZA =======================
with tabs[2]:
    st.header("Limpieza de datos: ¿por qué importa?")
    st.markdown("Antes de analizar, corregimos tres problemas. Esta pestaña usa **todos** los datos.")
    st.table(pd.DataFrame({
        "Técnica": ["Imputación por mediana", "Capping (winsorización)", "Estandarización z-score"],
        "Dónde": [f"{D['nulos']['satisfaccion']} nulos en satisfacción (mediana {D['mediana_sat']:.0f}) y "
                  f"{D['nulos']['uso_pc_min']} en uso de computadora (mediana {D['mediana_pc']:.0f})",
                  f"{int((raw['duracion_min'] > lim_sup).sum())} visitas de más de {lim_sup:.0f} min "
                  f"(salida no registrada) se recortan a {lim_sup:.0f}",
                  "Duración, libros, uso de computadora y consultas (para K-means)"],
        "¿Por qué esta y no otra?": [
            "La mediana no se mueve por valores extremos; borrar filas habría costado ~23% de los datos.",
            "Borrar esas visitas perdería datos reales: el alumno sí fue, solo falló el registro.",
            "K-means mide distancias: sin z-score los minutos aplastarían a los libros. Min-max se "
            "deforma con valores extremos."]}))

    a_ex = raw.loc[raw.periodo == "Exámenes", "duracion_min"]
    a_no = raw.loc[raw.periodo == "Normal", "duracion_min"]
    T_antes = prueba_t(a_ex, a_no)
    l1, l2 = st.columns(2)
    with l1:
        fig, ax = plt.subplots(figsize=(6, 3.8))
        ax.boxplot([raw["duracion_min"], df["duracion_min"]]); ax.set_xticklabels(["Antes", "Después"])
        ax.set_ylabel("Duración de la visita (minutos)")
        ax.set_title("Antes y después del capping"); mostrar(fig)
    with l2:
        st.markdown("##### Cómo cambian los números")
        st.table(pd.DataFrame({
            "": ["Media (min)", "Desviación estándar", "Máximo (min)",
                 "Diferencia exámenes − normal (min)", "Valor p de la prueba t"],
            "Antes": [f"{raw['duracion_min'].mean():.1f}", f"{raw['duracion_min'].std():.1f}",
                      f"{raw['duracion_min'].max():.0f}", f"{T_antes['dif']:.1f}", f"{T_antes['p']:.3f}"],
            "Después": [f"{df['duracion_min'].mean():.1f}", f"{df['duracion_min'].std():.1f}",
                        f"{df['duracion_min'].max():.1f}", f"{T['dif']:.1f}", f"{T['p']:.3f}"]}))
    st.error(f"**Si no hubiéramos limpiado**, la prueba t daría p = {T_antes['p']:.2f}: concluiríamos que "
             f"en exámenes los alumnos *no* se quedan más tiempo. Después de limpiar, p = {T['p']:.3f}: "
             f"la diferencia es real. Una mala limpieza lleva a una mala decisión.")

# ======================= 4. EVIDENCIA =======================
with tabs[3]:
    st.header("La evidencia: ¿lo que vemos es real o es casualidad?")
    st.markdown("Esta pestaña usa **todos** los datos limpios.")
    st.subheader("A) ¿En exámenes los alumnos se quedan más tiempo?")
    st.markdown("**H0:** la duración promedio es igual en exámenes y en periodo normal.  \n"
                "**H1:** la duración promedio es distinta.")
    e1, e2, e3 = st.columns(3)
    e1.metric("Exámenes", f"{ex_all.mean():.1f} min")
    e2.metric("Periodo normal", f"{no_all.mean():.1f} min")
    e3.metric("Diferencia", f"{T['dif']:.1f} min", f"p = {T['p']:.3f}")
    st.markdown(
        f"Como **p = {T['p']:.3f} < 0.05**, rechazamos H0: la diferencia no es casualidad. Con 95% de "
        f"confianza, en exámenes los alumnos se quedan entre **{T['ic'][0]:.1f} y {T['ic'][1]:.1f} "
        f"minutos más**. El intervalo no incluye el 0, así que confirma lo mismo.")

    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.boxplot([no_all, ex_all]); ax.set_xticklabels(["Periodo normal", "Semana de exámenes"])
    ax.set_ylabel("Duración de la visita (minutos)"); ax.set_title("Duración de la visita por periodo")
    mostrar(fig)

    st.subheader("B) ¿Qué pasa con la satisfacción cuando se llena?")
    s1, s2, s3 = st.columns(3)
    s1.metric("Correlación de Pearson (r)", f"{r_pearson:.2f}")
    s2.metric("R²", f"{r_pearson ** 2:.2f}")
    s3.metric("Por cada +10 pts de ocupación", f"{reg.slope * 10:.2f} pts de satisfacción")
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.scatter(real["ocupacion_pct"], real["satisfaccion_real"], alpha=0.35, color="#4C72B0")
    xs = np.linspace(real["ocupacion_pct"].min(), real["ocupacion_pct"].max(), 50)
    ax.plot(xs, reg.intercept + reg.slope * xs, color="red", label="Recta de regresión")
    ax.set_xlabel("Ocupación de mesas al llegar (%)"); ax.set_ylabel("Satisfacción (1 a 10)")
    ax.set_title(f"Entre más lleno, menos satisfechos (r = {r_pearson:.2f})"); ax.legend(); mostrar(fig)
    st.markdown(f"Ecuación: **satisfacción = {reg.intercept:.2f} − {abs(reg.slope):.3f} × ocupación**. "
                f"La ocupación explica cerca del {r_pearson ** 2 * 100:.0f}% de las diferencias en "
                f"satisfacción. Se usaron solo las {len(real)} respuestas reales de la encuesta.")

    with st.expander("Supuestos y limitaciones"):
        st.markdown(
            "- **Varianzas iguales** (Levene): se cumple.\n"
            "- **Normalidad de la duración:** no es normal (hay visitas rápidas y largas), pero con más de "
            "170 datos por grupo la prueba t es confiable; una prueba que no exige normalidad "
            "(Mann-Whitney) da la misma conclusión.\n"
            "- **Residuos de la regresión:** normales y con dispersión pareja.\n"
            "- **Tamaño del efecto:** pequeño a moderado (d de Cohen ≈ 0.30).\n"
            "- **Correlación no implica causalidad:** la ocupación alta se asocia con menos satisfacción, "
            "pero pueden influir el ruido, la falta de computadoras u otros factores.\n"
            "- **Datos simulados:** las relaciones salen de un dataset de diseño propio, no de mediciones reales.")

# ======================= 5. K-MEANS =======================
with tabs[4]:
    st.header("¿Qué tipos de visitantes hay?")
    st.markdown(f"Con **K-means** agrupamos las visitas según cuánto se quedan, cuántos libros piden, "
                f"cuánto usan computadora y cuánto consultan. Probamos de 2 a 8 grupos y elegimos el que "
                f"mejor separa, según el **coeficiente de silueta** (entre más alto, mejor): "
                f"**k = {D['k']}** (silueta = {D['sil'][D['k']]:.2f}).")
    k1, k2 = st.columns(2)
    with k1:
        fig, ax = plt.subplots(figsize=(6, 3.8))
        ax.plot(list(D["sil"]), list(D["sil"].values()), marker="o")
        ax.axvline(D["k"], color="red", ls="--", label=f"k elegido = {D['k']}")
        ax.set_xlabel("Número de grupos (k)"); ax.set_ylabel("Coeficiente de silueta")
        ax.set_title("¿Cuántos grupos? El de mayor silueta"); ax.legend(); mostrar(fig)
    with k2:
        fig, ax = plt.subplots(figsize=(6, 3.8))
        for nombre, g in df.groupby("segmento"):
            ax.scatter(g["duracion_min"], g["uso_pc_min"], alpha=0.55, label=nombre,
                       color=COLORES.get(nombre))
        ax.set_xlabel("Duración de la visita (minutos)"); ax.set_ylabel("Minutos usando computadora")
        ax.set_title("Los grupos de visitantes"); ax.legend(); mostrar(fig)

    perfil = sql("SELECT segmento, count(id_visita) AS Visitas, avg(duracion_min) AS Duracion, "
                 "avg(libros_prestados) AS Libros, avg(uso_pc_min) AS Computadora, "
                 "avg(consultas_personal) AS Consultas FROM df GROUP BY segmento",
                 df=df).set_index("segmento").rename(columns={"Duracion": "Duración"}).round(1)
    perfil["% del total"] = (perfil["Visitas"] / len(df) * 100).round(1)
    perfil["% en exámenes"] = seg_ex.round(0)
    st.dataframe(perfil.sort_values("Visitas", ascending=False))
    st.caption("Duración y computadora en minutos; libros y consultas, promedio por visita.")

    st.subheader("Conoce cada grupo")
    elegido = st.selectbox("Elige un tipo de visitante", list(perfil.sort_values("Visitas", ascending=False).index))
    if elegido in ACCIONES:
        p = perfil.loc[elegido]
        z1, z2, z3, z4 = st.columns(4)
        z1.metric("Duración", f"{p['Duración']:.0f} min")
        z2.metric("Libros por visita", f"{p['Libros']:.1f}")
        z3.metric("Computadora", f"{p['Computadora']:.0f} min")
        z4.metric("Consultas al personal", f"{p['Consultas']:.1f}")
        st.success(f"**{elegido}** ({p['% del total']:.0f}% de las visitas; {p['% en exámenes']:.0f}% "
                   f"ocurre en exámenes).  \n**Acción propuesta:** {ACCIONES[elegido]}")

    if not dff.empty:
        st.subheader("Con los filtros de la izquierda, ¿cómo se reparten?")
        r = dff["segmento"].value_counts(normalize=True).mul(100).sort_values()
        fig, ax = plt.subplots(figsize=(7, 2.8))
        ax.barh(r.index, r.values, color=[COLORES.get(i, "gray") for i in r.index])
        ax.set_xlabel("% de las visitas filtradas"); mostrar(fig)

# ======================= 6. CONCLUSIÓN =======================
with tabs[5]:
    st.header("Conclusión: la historia de los datos")
    st.markdown(
        f"### 1. El problema tiene hora y época\n"
        f"En una semana normal, entre las 12 y las 3 de la tarde las mesas están al **{ocup_pico_no:.0f}%**. "
        f"En semana de examen, a esa misma hora, llegan al **{ocup_pico_ex:.0f}%**: prácticamente no "
        f"queda lugar. Los lunes son el día más tranquilo.\n\n"
        f"### 2. No es casualidad\n"
        f"En exámenes los alumnos se quedan **{T['dif']:.0f} minutos más** (IC 95%: "
        f"{T['ic'][0]:.0f} a {T['ic'][1]:.0f} min, p = {T['p']:.3f}). Y entre más lleno está el lugar, "
        f"menos satisfechos salen: **{reg.slope * 10:.2f} puntos** por cada 10% más de ocupación "
        f"(r = {r_pearson:.2f}).\n\n"
        f"### 3. No todos los visitantes son iguales\n"
        f"Hay cuatro tipos. Los de **mesa larga** son el {seg_n['Mesa larga']:.0f}% de las visitas y "
        f"{seg_ex['Mesa larga']:.0f}% de ellos viene en exámenes: son quienes llenan las mesas.")
    st.subheader("Recomendación")
    st.info("**Reforzar el servicio entre 12 y 15 h en las semanas de examen, con acciones distintas "
            "para cada tipo de visitante, en lugar de ampliar el horario de todo el semestre.**")
    for nombre, accion in ACCIONES.items():
        st.markdown(f"- **{nombre}:** {accion}")
    st.markdown("**Lo que no recomendamos:** gastar en ampliar el horario general; la duración de la "
                "visita casi no cambia entre horarios, y fuera del pico y de exámenes hay lugar de sobra.")
    with st.expander("Limitaciones"):
        st.markdown("- Los datos son simulados con parámetros observados por el autor; antes de decidir "
                    "habría que validarlos con el registro real del centro de información.\n"
                    "- Correlación no implica causalidad.\n"
                    "- Civil tiene pocas visitas, por lo que sus resultados son menos confiables.")
    st.download_button("⬇️ Descargar datos con segmentos (CSV)",
                       df.drop(columns=[c + "_z" for c in VARS_KM] + ["cluster"]).to_csv(index=False),
                       file_name="visitas_segmentadas.csv", mime="text/csv")
