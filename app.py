"""
Aplicación Web de Screening Virtual contra la Malaria (Streamlit + Random Forest).

Este script despliega un modelo optimizado de Random Forest Regressor entrenado con
105 descriptores moleculares de RDKit previamente depurados y estandarizados con
StandardScaler, para predecir la afinidad de acoplamiento molecular (docking score
en kcal/mol, estilo AutoDock Vina).

Artefactos requeridos respecto a este archivo:
    - modelo/modelo_random_forest_malaria_optimo.joblib
    - scaler_malaria.joblib
"""

import io
import os
import joblib
import numpy as np
import pandas as pd
import altair as alt
import streamlit as st
import sklearn

# Permitir que Altair procese gráficos incluso si el CSV supera las 5,000 filas
alt.data_transformers.disable_max_rows()

# ==============================================================================
# 1. CONFIGURACIÓN GENERAL DE LA PÁGINA Y ESTILOS
# ==============================================================================
st.set_page_config(
    page_title="Screening Virtual - Malaria",
    page_icon="🦠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Estilos CSS sutiles y adaptables tanto al modo claro como al modo oscuro
st.markdown(
    """
    <style>
        .main-header {
            padding: 1.25rem 1.5rem;
            border-radius: 0.75rem;
            border: 1px solid rgba(128, 128, 128, 0.25);
            background: linear-gradient(135deg, rgba(16, 185, 129, 0.08), rgba(59, 130, 246, 0.08));
            margin-bottom: 1.25rem;
        }
        .main-header h1 {
            margin: 0 0 0.4rem 0;
            font-size: 2rem;
            line-height: 1.2;
        }
        .main-header p {
            margin: 0;
            font-size: 0.98rem;
            opacity: 0.9;
        }
        div[data-testid="stMetric"] {
            border: 1px solid rgba(128, 128, 128, 0.22);
            border-radius: 0.65rem;
            padding: 0.85rem 1rem;
            background-color: rgba(128, 128, 128, 0.04);
        }
        .small-note {
            font-size: 0.85rem;
            opacity: 0.8;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# ==============================================================================
# 2. CONSTANTES Y LISTA EXACTA DE LOS 105 DESCRIPTORES DEL MODELO
# ==============================================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RUTA_SCALER = os.path.join(BASE_DIR, "scaler_malaria.joblib")
RUTA_MODELO = os.path.join(BASE_DIR, "modelo", "modelo_random_forest_malaria_optimo.joblib")

# Orden exacto utilizado durante el entrenamiento (NO modificar el orden)
DESCRIPTORES_MODELO = [
    "MaxAbsEStateIndex", "MinAbsEStateIndex", "MinEStateIndex", "qed", "SPS", "MolWt",
    "FpDensityMorgan1", "FpDensityMorgan2", "FpDensityMorgan3", "BCUT2D_MWHI", "BCUT2D_MWLOW",
    "BCUT2D_CHGHI", "BCUT2D_CHGLO", "BCUT2D_LOGPLOW", "BCUT2D_MRHI", "BCUT2D_MRLOW", "AvgIpc",
    "BalabanJ", "BertzCT", "HallKierAlpha", "Ipc", "PEOE_VSA1", "PEOE_VSA10", "PEOE_VSA11",
    "PEOE_VSA12", "PEOE_VSA13", "PEOE_VSA14", "PEOE_VSA2", "PEOE_VSA3", "PEOE_VSA4", "PEOE_VSA6",
    "PEOE_VSA7", "PEOE_VSA8", "PEOE_VSA9", "SMR_VSA1", "SMR_VSA10", "SMR_VSA3", "SMR_VSA4",
    "SMR_VSA5", "SMR_VSA6", "SMR_VSA7", "SMR_VSA9", "SlogP_VSA1", "SlogP_VSA10", "SlogP_VSA11",
    "SlogP_VSA12", "SlogP_VSA2", "SlogP_VSA3", "SlogP_VSA4", "SlogP_VSA5", "SlogP_VSA6",
    "SlogP_VSA7", "SlogP_VSA8", "TPSA", "EState_VSA1", "EState_VSA10", "EState_VSA2", "EState_VSA3",
    "EState_VSA4", "EState_VSA5", "EState_VSA6", "EState_VSA7", "EState_VSA8", "EState_VSA9",
    "VSA_EState1", "VSA_EState10", "VSA_EState2", "VSA_EState3", "VSA_EState4", "VSA_EState5",
    "VSA_EState6", "VSA_EState7", "VSA_EState8", "VSA_EState9", "FractionCSP3", "NHOHCount",
    "NOCount", "NumAliphaticHeterocycles", "NumAliphaticRings", "NumAmideBonds",
    "NumAromaticCarbocycles", "NumAromaticHeterocycles", "NumAromaticRings", "NumAtomStereoCenters",
    "NumHAcceptors", "NumHDonors", "NumHeteroatoms", "NumHeterocycles", "NumRotatableBonds",
    "NumSaturatedHeterocycles", "NumSaturatedRings", "RingCount", "MolLogP", "fr_Ar_N",
    "fr_Ar_NH", "fr_C_O", "fr_NH0", "fr_NH1", "fr_aniline", "fr_aryl_methyl", "fr_bicyclic",
    "fr_ether", "fr_halogen", "fr_para_hydroxylation", "fr_pyridine",
]


# ==============================================================================
# 3. FUNCIONES AUXILIARES Y CARGA DE ARTEFACTOS
# ==============================================================================
@st.cache_resource(show_spinner="Cargando modelo Random Forest y StandardScaler...")
def cargar_artefactos():
    """Carga y almacena en caché el StandardScaler y el RandomForestRegressor."""
    if not os.path.exists(RUTA_SCALER):
        raise FileNotFoundError(f"No se encontró el archivo '{os.path.basename(RUTA_SCALER)}'.")
    if not os.path.exists(RUTA_MODELO):
        raise FileNotFoundError(f"No se encontró el archivo '{os.path.relpath(RUTA_MODELO, BASE_DIR)}'.")

    scaler_obj = joblib.load(RUTA_SCALER)
    modelo_obj = joblib.load(RUTA_MODELO)
    return scaler_obj, modelo_obj


def leer_csv_seguro(archivo_subido, separador: str) -> pd.DataFrame:
    """Lee un archivo CSV intentando primero UTF-8 y luego Latin-1 como respaldo."""
    contenido = archivo_subido.getvalue()
    if len(contenido.strip()) == 0:
        raise ValueError("El archivo CSV está vacío.")

    for encoding in ("utf-8", "latin-1"):
        try:
            return pd.read_csv(io.BytesIO(contenido), sep=separador, encoding=encoding)
        except UnicodeDecodeError:
            continue
    raise ValueError("No se pudo decodificar el archivo CSV. Guárdalo en formato UTF-8.")


def detectar_columna_id(df: pd.DataFrame) -> str | None:
    """Busca una columna candidata para identificar cada molécula en tablas y gráficos."""
    columnas_no_desc = [c for c in df.columns if c not in DESCRIPTORES_MODELO]
    if not columnas_no_desc:
        return None

    preferidas = ("molecule_id", "mol_id", "compound_id", "id", "name", "nombre", "title", "smiles")
    for pref in preferidas:
        for col in columnas_no_desc:
            if col.strip().lower() == pref:
                return col
    return columnas_no_desc[0]


def calcular_violaciones_lipinski(df: pd.DataFrame) -> pd.Series:
    """Calcula el número de violaciones a la Regla de los 5 de Lipinski (0 a 4)."""
    violaciones = (
        (df["MolWt"] > 500).astype(int)
        + (df["MolLogP"] > 5).astype(int)
        + (df["NumHDonors"] > 5).astype(int)
        + (df["NumHAcceptors"] > 10).astype(int)
    )
    return violaciones


def clasificar_afinidad(valores: pd.Series, umbral_hit: float) -> pd.Series:
    """Clasifica compuestos según el umbral de docking (más negativo = mejor afinidad)."""
    condiciones = [
        valores <= umbral_hit,
        (valores > umbral_hit) & (valores <= umbral_hit + 1.5),
    ]
    etiquetas = ["🟢 Hit Prometedor", "🟡 Moderado"]
    return pd.Series(np.select(condiciones, etiquetas, default="⚪ Baja Afinidad"), index=valores.index)


def ejecutar_inferencia(
    df_datos: pd.DataFrame,
    scaler_obj,
    modelo_obj,
    estrategia_nulos: str,
) -> tuple[pd.DataFrame, dict]:
    """
    Valida, limpia, estandariza y predice la afinidad molecular.

    No recorta valores silenciosamente para respetar exactamente el entrenamiento;
    en su lugar, reporta diagnósticos de dominio de aplicabilidad (|z-score| > 5).
    """
    columnas_faltantes = [col for col in DESCRIPTORES_MODELO if col not in df_datos.columns]
    if columnas_faltantes:
        raise ValueError(
            f"Faltan {len(columnas_faltantes)} descriptores obligatorios: {', '.join(columnas_faltantes[:10])}"
            + ("..." if len(columnas_faltantes) > 10 else "")
        )

    # Extraer únicamente los 105 descriptores en el orden exacto
    X_raw = df_datos[DESCRIPTORES_MODELO].copy()

    # Convertir a numérico (valores textuales corruptos pasan a NaN) y reemplazar inf por NaN
    X_raw = X_raw.apply(pd.to_numeric, errors="coerce")
    X_raw.replace([np.inf, -np.inf], np.nan, inplace=True)

    filas_con_nulos = X_raw.isna().any(axis=1)
    n_filas_invalidas = int(filas_con_nulos.sum())
    n_eliminadas = 0
    n_imputadas = 0

    df_valido = df_datos.copy()
    if n_filas_invalidas > 0:
        if estrategia_nulos == "eliminar":
            df_valido = df_datos.loc[~filas_con_nulos].reset_index(drop=True)
            X_raw = X_raw.loc[~filas_con_nulos].reset_index(drop=True)
            n_eliminadas = n_filas_invalidas
        else:
            # Imputar con la media de entrenamiento guardada en el StandardScaler (o mediana local si no existe)
            if hasattr(scaler_obj, "mean_") and len(scaler_obj.mean_) == len(DESCRIPTORES_MODELO):
                medias = pd.Series(scaler_obj.mean_, index=DESCRIPTORES_MODELO)
            else:
                medias = X_raw.median().fillna(0.0)
            X_raw = X_raw.fillna(medias)
            n_imputadas = n_filas_invalidas

    if len(X_raw) == 0:
        raise ValueError(
            "Todas las filas contenían valores nulos o infinitos y fueron descartadas. "
            "Cambia la opción a imputación en la barra lateral o revisa tu CSV."
        )

    # Respetar si el scaler se ajustó con nombres de columnas (DataFrame) o con matriz NumPy
    X_para_escalar = X_raw if hasattr(scaler_obj, "feature_names_in_") else X_raw.to_numpy()
    X_scaled = scaler_obj.transform(X_para_escalar)

    # Predicción con Random Forest optimizado
    predicciones = modelo_obj.predict(X_scaled)

    # Diagnóstico de dominio de aplicabilidad (valores extremos respecto al entrenamiento)
    conteo_outliers = np.sum(np.abs(X_scaled) > 5.0, axis=1)
    dominio = np.where(
        conteo_outliers == 0,
        "Dentro del dominio",
        np.where(conteo_outliers <= 5, "Revisar (1-5 ext.)", "Fuera de dominio (>5 ext.)"),
    )

    # Construir DataFrame de resultados preservando las columnas originales del usuario
    df_resultado = df_valido.copy()
    df_resultado["Predicted_Affinity"] = np.round(predicciones, 4)
    df_resultado["Lipinski_Violations"] = calcular_violaciones_lipinski(X_raw).values
    df_resultado["Outlier_Descriptors_Z5"] = conteo_outliers
    df_resultado["Applicability_Domain"] = dominio

    resumen = {
        "total_original": len(df_datos),
        "total_procesadas": len(df_resultado),
        "n_eliminadas": n_eliminadas,
        "n_imputadas": n_imputadas,
        "n_con_outliers": int(np.sum(conteo_outliers > 0)),
    }
    return df_resultado, resumen


def generar_plantilla_csv(scaler_obj=None) -> bytes:
    """Genera un CSV de ejemplo con los 105 descriptores exactos para facilitar pruebas."""
    fila_ejemplo = {"Molecule_ID": "MOL_001", "SMILES": "CN1C=NC2=C1C(=O)N(C(=O)N2C)C"}
    if scaler_obj is not None and hasattr(scaler_obj, "mean_") and len(scaler_obj.mean_) == len(DESCRIPTORES_MODELO):
        for desc, media in zip(DESCRIPTORES_MODELO, scaler_obj.mean_):
            fila_ejemplo[desc] = round(float(media), 5)
    else:
        for desc in DESCRIPTORES_MODELO:
            fila_ejemplo[desc] = 0.0

    df_plantilla = pd.DataFrame([fila_ejemplo])
    return df_plantilla.to_csv(index=False).encode("utf-8")


def dataframe_a_csv_bytes(df: pd.DataFrame) -> bytes:
    """Convierte un DataFrame a bytes UTF-8 para descarga directa."""
    return df.to_csv(index=False).encode("utf-8")


# ==============================================================================
# 4. INICIALIZACIÓN DE ESTADO Y CARGA DE MODELOS
# ==============================================================================
if "df_resultado" not in st.session_state:
    st.session_state.df_resultado = None
if "resumen_ejecucion" not in st.session_state:
    st.session_state.resumen_ejecucion = None
if "col_id_detectada" not in st.session_state:
    st.session_state.col_id_detectada = None
if "nombre_archivo" not in st.session_state:
    st.session_state.nombre_archivo = None

artefactos_cargados = False
scaler, rf_modelo = None, None
error_carga = None

try:
    scaler, rf_modelo = cargar_artefactos()
    n_feat_modelo = getattr(rf_modelo, "n_features_in_", len(DESCRIPTORES_MODELO))
    if n_feat_modelo != len(DESCRIPTORES_MODELO):
        error_carga = (
            f"El modelo espera {n_feat_modelo} descriptores, pero la lista configurada tiene "
            f"{len(DESCRIPTORES_MODELO)}."
        )
    else:
        artefactos_cargados = True
except Exception as exc:
    error_carga = str(exc)

# ==============================================================================
# 5. BARRA LATERAL (ESTADO, PARÁMETROS Y PLANTILLA)
# ==============================================================================
with st.sidebar:
    st.header("⚙️ Panel de Control")

    if artefactos_cargados:
        st.success("✅ Modelo y Scaler cargados")
        with st.expander("Detalles del modelo", expanded=False):
            st.write(f"**Algoritmo:** `{type(rf_modelo).__name__}`")
            st.write(f"**Árboles (`n_estimators`):** `{getattr(rf_modelo, 'n_estimators', 'N/A')}`")
            st.write(f"**Descriptores:** `{len(DESCRIPTORES_MODELO)}`")
            st.write(f"**scikit-learn activo:** `{sklearn.__version__}`")
    else:
        st.error("❌ Error al cargar artefactos")
        st.caption(error_carga)
        st.info(
            "Asegúrate de subir `modelo/modelo_random_forest_malaria_optimo.joblib` y "
            "`scaler_malaria.joblib` en el repositorio de GitHub."
        )

    st.divider()
    st.subheader("Parámetros de Screening")

    umbral_hit = st.slider(
        "Umbral de Hit (kcal/mol)",
        min_value=-12.0,
        max_value=-4.0,
        value=-8.0,
        step=0.1,
        help="En AutoDock Vina, valores más negativos indican mayor afinidad de unión.",
    )

    opcion_nulos = st.radio(
        "Tratamiento de nulos / infinitos",
        options=["eliminar", "imputar"],
        format_func=lambda x: (
            "Eliminar filas incompletas" if x == "eliminar" else "Imputar con media del Scaler"
        ),
        help="Define cómo actuar si el CSV cargado contiene NaN, texto o valores infinitos.",
    )

    separador_csv = st.selectbox(
        "Separador del CSV",
        options=[",", ";", "\t"],
        format_func=lambda s: {",": "Coma (,)", ";": "Punto y coma (;)", "\t": "Tabulación"}[s],
    )

    ordenar_mejor = st.checkbox("Ordenar por mejor afinidad", value=True)

    st.divider()
    st.subheader("📄 Plantilla de Entrada")
    st.download_button(
        label="Descargar CSV de ejemplo",
        data=generar_plantilla_csv(scaler),
        file_name="plantilla_105_descriptores_malaria.csv",
        mime="text/csv",
        use_container_width=True,
        help="Incluye las 105 columnas exactas rellenadas con la media de entrenamiento.",
    )

# ==============================================================================
# 6. ENCABEZADO PRINCIPAL Y PESTAÑAS
# ==============================================================================
st.markdown(
    """
    <div class="main-header">
        <h1>🦠 Screening Virtual contra la Malaria</h1>
        <p>
            Predicción masiva e individual de <strong>afinidad de acoplamiento molecular (docking score)</strong>
            mediante un modelo optimizado de <strong>Random Forest Regressor</strong> y 105 descriptores de RDKit.
            Valores más negativos (kcal/mol) indican una mayor afinidad predicha.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_batch, tab_viz, tab_single, tab_info = st.tabs(
    [
        "📂 Screening Masivo (CSV)",
        "📊 Visualización y Análisis",
        "🧪 Predicción Individual",
        "📘 Descriptores y Despliegue",
    ]
)

# ------------------------------------------------------------------------------
# PESTAÑA 1: SCREENING MASIVO POR CSV
# ------------------------------------------------------------------------------
with tab_batch:
    archivo_subido = st.file_uploader(
        "Sube tu archivo CSV con los descriptores calculados de RDKit:",
        type=["csv"],
        help="El archivo puede incluir columnas extra (ID, SMILES, etc.); se conservarán en el resultado.",
    )

    if archivo_subido is not None:
        try:
            df_usuario = leer_csv_seguro(archivo_subido, separador_csv)
            faltantes = [c for c in DESCRIPTORES_MODELO if c not in df_usuario.columns]

            col_info_1, col_info_2, col_info_3 = st.columns(3)
            col_info_1.metric("Filas detectadas", f"{len(df_usuario):,}")
            col_info_2.metric("Columnas totales", f"{df_usuario.shape[1]}")
            col_info_3.metric(
                "Descriptores encontrados",
                f"{len(DESCRIPTORES_MODELO) - len(faltantes)} / {len(DESCRIPTORES_MODELO)}",
            )

            with st.expander("Vista previa de los datos cargados (primeras 10 filas)", expanded=True):
                st.dataframe(df_usuario.head(10), use_container_width=True)

            if faltantes:
                st.error(
                    f"❌ El archivo no contiene todos los descriptores necesarios. "
                    f"Faltan **{len(faltantes)}** columnas:"
                )
                st.write(faltantes)
            else:
                boton_deshabilitado = not artefactos_cargados
                if st.button(
                    "⚡ Iniciar Predicción de Afinidad",
                    type="primary",
                    disabled=boton_deshabilitado,
                ):
                    with st.spinner("Estandarizando descriptores y ejecutando screening..."):
                        df_res, resumen = ejecutar_inferencia(
                            df_usuario, scaler, rf_modelo, opcion_nulos
                        )
                        st.session_state.df_resultado = df_res
                        st.session_state.resumen_ejecucion = resumen
                        st.session_state.col_id_detectada = detectar_columna_id(df_usuario)
                        st.session_state.nombre_archivo = archivo_subido.name

        except Exception as exc:
            st.error(f"❌ No se pudo procesar el archivo: {exc}")

    # Mostrar resultados almacenados en sesión (se actualizan dinámicamente al mover el umbral)
    if st.session_state.df_resultado is not None:
        df_mostrar = st.session_state.df_resultado.copy()
        resumen = st.session_state.resumen_ejecucion
        col_id = st.session_state.col_id_detectada

        df_mostrar["Classification"] = clasificar_afinidad(
            df_mostrar["Predicted_Affinity"], umbral_hit
        )
        if ordenar_mejor:
            df_mostrar = df_mostrar.sort_values("Predicted_Affinity", ascending=True).reset_index(
                drop=True
            )

        st.divider()
        st.success(f"🎉 Screening completado para **{st.session_state.nombre_archivo}**.")

        # Alertas de limpieza si aplicaron
        if resumen["n_eliminadas"] > 0:
            st.warning(
                f"Se eliminaron **{resumen['n_eliminadas']}** filas por contener valores nulos o infinitos."
            )
        if resumen["n_imputadas"] > 0:
            st.info(
                f"Se imputaron valores nulos/infinitos en **{resumen['n_imputadas']}** filas "
                "usando la media del StandardScaler."
            )

        n_hits = int((df_mostrar["Predicted_Affinity"] <= umbral_hit).sum())
        pct_hits = (n_hits / len(df_mostrar)) * 100 if len(df_mostrar) > 0 else 0.0

        m1, m2, m3, m4 = st.columns(4)
        m1.metric(
            "Mejor Docking",
            f"{df_mostrar['Predicted_Affinity'].min():.3f} kcal/mol",
        )
        m2.metric(
            "Afinidad Promedio",
            f"{df_mostrar['Predicted_Affinity'].mean():.3f} kcal/mol",
        )
        m3.metric(
            f"Hits (≤ {umbral_hit:.1f})",
            f"{n_hits:,}",
            delta=f"{pct_hits:.1f}%",
        )
        m4.metric(
            "Moléculas Procesadas",
            f"{len(df_mostrar):,}",
        )

        # Reordenar columnas prioritarias al frente para mejor lectura
        cols_prioritarias = []
        if col_id and col_id in df_mostrar.columns:
            cols_prioritarias.append(col_id)
        cols_prioritarias += [
            "Predicted_Affinity",
            "Classification",
            "Lipinski_Violations",
            "Applicability_Domain",
            "Outlier_Descriptors_Z5",
        ]
        cols_restantes = [c for c in df_mostrar.columns if c not in cols_prioritarias]
        df_mostrar = df_mostrar[cols_prioritarias + cols_restantes]

        st.subheader("Resultados del Screening")
        solo_hits_vista = st.checkbox("Mostrar únicamente Hits prometedores en la tabla", value=False)
        df_tabla = (
            df_mostrar[df_mostrar["Predicted_Affinity"] <= umbral_hit]
            if solo_hits_vista
            else df_mostrar
        )
        max_filas = st.slider(
            "Filas visibles en tabla",
            min_value=10,
            max_value=min(500, max(10, len(df_tabla))),
            value=min(50, max(10, len(df_tabla))),
            step=10,
        )
        st.dataframe(df_tabla.head(max_filas), use_container_width=True)

        # Botones de descarga
        c_dl1, c_dl2 = st.columns(2)
        c_dl1.download_button(
            label="📥 Descargar Resultados Completos (CSV)",
            data=dataframe_a_csv_bytes(df_mostrar),
            file_name="predicciones_afinidad_malaria.csv",
            mime="text/csv",
            use_container_width=True,
        )
        df_hits_export = df_mostrar[df_mostrar["Predicted_Affinity"] <= umbral_hit]
        c_dl2.download_button(
            label=f"⭐ Descargar Solo Hits ({len(df_hits_export):,}) (CSV)",
            data=dataframe_a_csv_bytes(df_hits_export),
            file_name="hits_prometedores_malaria.csv",
            mime="text/csv",
            disabled=len(df_hits_export) == 0,
            use_container_width=True,
        )

# ------------------------------------------------------------------------------
# PESTAÑA 2: VISUALIZACIÓN Y ANÁLISIS
# ------------------------------------------------------------------------------
with tab_viz:
    if st.session_state.df_resultado is None:
        st.info("Ejecuta primero un screening en la pestaña **Screening Masivo (CSV)** para ver los gráficos.")
    else:
        df_viz = st.session_state.df_resultado.copy()
        col_id = st.session_state.col_id_detectada
        etiqueta_id = col_id if (col_id and col_id in df_viz.columns) else "Indice_Fila"
        if etiqueta_id == "Indice_Fila":
            df_viz["Indice_Fila"] = [f"Mol_{i+1}" for i in range(len(df_viz))]
        else:
            df_viz[etiqueta_id] = df_viz[etiqueta_id].astype(str)

        g1, g2 = st.columns(2)

        with g1:
            st.subheader("Distribución de Afinidad Predicha")
            hist = (
                alt.Chart(df_viz)
                .mark_bar(color="#10b981", opacity=0.85, cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
                .encode(
                    x=alt.X(
                        "Predicted_Affinity:Q",
                        bin=alt.Bin(maxbins=30),
                        title="Afinidad Predicha (kcal/mol)",
                    ),
                    y=alt.Y("count():Q", title="Número de Moléculas"),
                    tooltip=[alt.Tooltip("count():Q", title="Cantidad")],
                )
            )
            linea_umbral = (
                alt.Chart(pd.DataFrame({"umbral": [umbral_hit]}))
                .mark_rule(color="#ef4444", strokeDash=[6, 4], size=2)
                .encode(x="umbral:Q")
            )
            st.altair_chart((hist + linea_umbral).properties(height=340), use_container_width=True)
            st.caption(f"La línea roja discontinua marca el umbral de Hit actual ({umbral_hit:.1f} kcal/mol).")

        with g2:
            st.subheader("Top 15 Compuestos Más Prometedores")
            df_top = df_viz.nsmallest(15, "Predicted_Affinity").copy()
            # Evitar etiquetas duplicadas si el ID se repite
            df_top["_Label"] = [
                f"{val[:22]}... (#{i+1})" if len(val) > 22 else f"{val} (#{i+1})"
                for i, val in enumerate(df_top[etiqueta_id])
            ]
            bar_top = (
                alt.Chart(df_top)
                .mark_bar(color="#3b82f6", cornerRadiusTopRight=3, cornerRadiusBottomRight=3)
                .encode(
                    x=alt.X("Predicted_Affinity:Q", title="Afinidad Predicha (kcal/mol)"),
                    y=alt.Y("_Label:N", sort="x", title="Compuesto"),
                    tooltip=[
                        alt.Tooltip(f"{etiqueta_id}:N", title="ID"),
                        alt.Tooltip("Predicted_Affinity:Q", title="Afinidad (kcal/mol)", format=".4f"),
                        alt.Tooltip("Lipinski_Violations:Q", title="Violaciones Lipinski"),
                        alt.Tooltip("Applicability_Domain:N", title="Dominio"),
                    ],
                )
                .properties(height=340)
            )
            st.altair_chart(bar_top, use_container_width=True)

        st.divider()
        g3, g4 = st.columns(2)

        with g3:
            st.subheader("Espacio Químico (Peso Molecular vs LogP)")
            df_scatter = df_viz.sample(5000, random_state=42) if len(df_viz) > 5000 else df_viz
            scatter = (
                alt.Chart(df_scatter)
                .mark_circle(size=55, opacity=0.75)
                .encode(
                    x=alt.X("MolWt:Q", title="Peso Molecular (MolWt)"),
                    y=alt.Y("MolLogP:Q", title="Lipofilicidad (MolLogP)"),
                    color=alt.Color(
                        "Predicted_Affinity:Q",
                        scale=alt.Scale(scheme="viridis", reverse=True),
                        title="kcal/mol",
                    ),
                    tooltip=[
                        alt.Tooltip(f"{etiqueta_id}:N", title="ID"),
                        alt.Tooltip("Predicted_Affinity:Q", format=".3f", title="Afinidad"),
                        alt.Tooltip("MolWt:Q", format=".1f"),
                        alt.Tooltip("MolLogP:Q", format=".2f"),
                        alt.Tooltip("Lipinski_Violations:Q", title="Violaciones Lipinski"),
                    ],
                )
                .interactive()
                .properties(height=340)
            )
            st.altair_chart(scatter, use_container_width=True)
            if len(df_viz) > 5000:
                st.caption("Se muestra una muestra aleatoria de 5,000 moléculas para mantener la fluidez.")

        with g4:
            st.subheader("Importancia de Descriptores (Random Forest)")
            if artefactos_cargados and hasattr(rf_modelo, "feature_importances_"):
                df_imp = (
                    pd.DataFrame(
                        {
                            "Descriptor": DESCRIPTORES_MODELO,
                            "Importancia": rf_modelo.feature_importances_,
                        }
                    )
                    .nlargest(15, "Importancia")
                )
                chart_imp = (
                    alt.Chart(df_imp)
                    .mark_bar(color="#8b5cf6", cornerRadiusTopRight=3, cornerRadiusBottomRight=3)
                    .encode(
                        x=alt.X("Importancia:Q", title="Importancia Relativa"),
                        y=alt.Y("Descriptor:N", sort="-x", title="Descriptor RDKit"),
                        tooltip=[
                            "Descriptor:N",
                            alt.Tooltip("Importancia:Q", format=".4f"),
                        ],
                    )
                    .properties(height=340)
                )
                st.altair_chart(chart_imp, use_container_width=True)
            else:
                st.info("El modelo cargado no expone importancias de características.")

# ------------------------------------------------------------------------------
# PESTAÑA 3: PREDICCIÓN INDIVIDUAL
# ------------------------------------------------------------------------------
with tab_single:
    st.subheader("Evaluación de una Sola Molécula")
    st.markdown(
        "Edita los valores en la tabla (inicializados con la media de entrenamiento) "
        "o pega directamente los 105 valores separados por comas."
    )

    valores_base = (
        scaler.mean_
        if (artefactos_cargados and hasattr(scaler, "mean_") and len(scaler.mean_) == len(DESCRIPTORES_MODELO))
        else np.zeros(len(DESCRIPTORES_MODELO))
    )

    modo_entrada = st.radio(
        "Método de ingreso:",
        ["Tabla editable", "Pegar 105 valores separados por coma"],
        horizontal=True,
    )

    df_single_input = None

    if modo_entrada == "Tabla editable":
        df_editor_base = pd.DataFrame(
            {"Descriptor": DESCRIPTORES_MODELO, "Valor": np.round(valores_base, 5)}
        )
        df_editado = st.data_editor(
            df_editor_base,
            use_container_width=True,
            height=360,
            disabled=["Descriptor"],
            hide_index=True,
        )
        df_single_input = pd.DataFrame([dict(zip(df_editado["Descriptor"], df_editado["Valor"]))])
    else:
        texto_valores = st.text_area(
            "Pega exactamente 105 números separados por comas (en el orden del modelo):",
            height=140,
            placeholder="12.34, 0.12, -0.45, 0.72, ...",
        )
        if texto_valores.strip():
            partes = [p.strip() for p in texto_valores.replace("\n", ",").split(",") if p.strip() != ""]
            if len(partes) != len(DESCRIPTORES_MODELO):
                st.warning(f"Se detectaron {len(partes)} valores. Se requieren exactamente {len(DESCRIPTORES_MODELO)}.")
            else:
                try:
                    nums = [float(p) for p in partes]
                    df_single_input = pd.DataFrame([dict(zip(DESCRIPTORES_MODELO, nums))])
                except ValueError:
                    st.error("Todos los valores pegados deben ser numéricos.")

    if st.button("🔬 Predecir Molécula", disabled=(not artefactos_cargados or df_single_input is None)):
        try:
            df_res_single, _ = ejecutar_inferencia(df_single_input, scaler, rf_modelo, "imputar")
            afinidad = float(df_res_single["Predicted_Affinity"].iloc[0])
            lipinski = int(df_res_single["Lipinski_Violations"].iloc[0])
            dom = str(df_res_single["Applicability_Domain"].iloc[0])
            clase = clasificar_afinidad(df_res_single["Predicted_Affinity"], umbral_hit).iloc[0]

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Afinidad Predicha", f"{afinidad:.4f} kcal/mol")
            c2.metric("Clasificación", clase)
            c3.metric("Violaciones Lipinski", f"{lipinski} / 4")
            c4.metric("Dominio", dom)
        except Exception as exc:
            st.error(f"Error durante la predicción individual: {exc}")

# ------------------------------------------------------------------------------
# PESTAÑA 4: DESCRIPTORES Y GUÍA DE DESPLIEGUE EN GITHUB
# ------------------------------------------------------------------------------
with tab_info:
    st.subheader("Lista Exacta de Descriptores (105)")
    df_desc_info = pd.DataFrame(
        {
            "Orden": range(1, len(DESCRIPTORES_MODELO) + 1),
            "Descriptor": DESCRIPTORES_MODELO,
        }
    )
    if artefactos_cargados and hasattr(scaler, "mean_") and hasattr(scaler, "scale_"):
        df_desc_info["Media (Scaler)"] = np.round(scaler.mean_, 4)
        df_desc_info["Desv. Estándar (Scaler)"] = np.round(scaler.scale_, 4)

    st.dataframe(df_desc_info, use_container_width=True, height=320, hide_index=True)

    st.divider()
    st.subheader("🚀 Cómo desplegar esta app desde GitHub")
    st.markdown(
        """
        1. Crea un repositorio en **GitHub** (por ejemplo, `screening-malaria-rf`).
        2. Sube los archivos al repositorio respetando esta estructura:
           - `app.py` (en la raíz)
           - `requirements.txt` (en la raíz, con las librerías y versiones exactas)
           - `modelo/modelo_random_forest_malaria_optimo.joblib` (dentro de la carpeta `modelo`)
           - `scaler_malaria.joblib` (en la raíz)
        3. Si el archivo `.joblib` del modelo supera los **100 MB**, comprímelo desde tu cuaderno con
           `joblib.dump(modelo, "modelo_random_forest_malaria_optimo.joblib", compress=3)` o súbelo usando **Git LFS**.
        4. Ingresa a [share.streamlit.io](https://share.streamlit.io/), conecta tu cuenta de GitHub,
           selecciona el repositorio, la rama (`main`) y el archivo principal (`app.py`).
        5. Haz clic en **Deploy** y en pocos minutos tendrás tu URL pública lista para compartir.
        """
    )
