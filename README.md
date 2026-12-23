# CRM Intelligence — ACA 1 (CUN)
Versión adaptada al notebook ACA1_CRM_Intelligence (2). Fuente única: Online Retail II, UCI Machine Learning Repository (2009–2011). Predicción de no recompra en 90 días (no abandono definitivo). Importes históricos brutos en GBP.

## Reproducir en Colab
1. Guarda online_retail_II.csv o archive (4).zip en Google Drive > Mi unidad > ACA1_CRM.
2. Abre ACA1_CRM_Intelligence_Final.ipynb en Colab y ejecuta todas las celdas en orden; autoriza el montaje de Drive.
3. Al terminar descarga ACA1_GitHub_Streamlit_v2.zip. Los archivos quedan también en ACA1_CRM/resultados_streamlit_v2.
4. Sustituye TODA la carpeta de publicación por esos artefactos nuevos para que versiones y métricas coincidan. Descarga el notebook ejecutado; revisa que no incluya información privada.
5. Si publicas el paquete preparado aquí directamente, usa Python 3.12 (entrenado con scikit-learn 1.8.0); si vuelves a entrenar en Colab usa el mismo Python indicado en version_entorno.txt y sus requirements.txt. No mezclar modelos de versiones anteriores.

## GitHub y Streamlit
Sube los archivos descomprimidos a la raíz de un repositorio público propio: app.py, requirements.txt, modelos.joblib, metricas.csv, perfiles_clientes.csv, README.md, notebook final; opcionalmente CSV de auditoría, validación, resumen, horizontes y ranking. No subas el ZIP ni el CSV original.
En https://share.streamlit.io/ selecciona Create app, el repositorio, rama main y Main file path app.py. En Advanced settings selecciona la versión de Python del entrenamiento. Deploy. Prueba en una ventana incógnita las tres pestañas, selector de modelo y descarga de ranking.
La app fue compilada y el backend verificado con los artefactos guardados; no se ejecutó el servidor Streamlit aquí ni se publicó.
Para uso local: pip install -r requirements.txt; streamlit run app.py.

## Metodología y resultados
Se conservan las seis variables, filtro original (precio no negativo) y política original de no eliminar duplicados exactos; se corrige la división aleatoria con múltiples cortes temporales. Logaritmo y escalado se integran en pipelines. Modelo seleccionado por ROC-AUC de validación, umbrales por F1 en validación. Prueba exclusivamente posterior. Los clientes pueden aparecer en diferentes cortes: no son observaciones independientes.
Cinco archivos de evaluación: metricas.csv, validacion.csv, resumen.csv, horizontes.csv, auditoria.csv.
Modelo seleccionado en validación: Regresión logística (ROC-AUC de validación 0.7570). En prueba: ROC-AUC 0.7479, AP 0.6657, F1 0.6787, recall 0.9683, precision 0.5225. RF presenta mejor F1 (0.6917) y MLP obtiene ROC-AUC de prueba 0.7489. Diferencias pequeñas; no declarar ganador universal. Las métricas cambian si se reentrena con otra versión.
Ranking no es la prueba: se puntúan 3.479 clientes al último corte histórico, sin etiqueta futura observable. El gasto de alertados es gasto pasado, no pérdida proyectada.

## Póster y sustentación
Completar integrantes, situación problema, objetivo, fuente, arquitectura del flujo, seis variables, matriz comparativa de métricas reales de metricas.csv, conclusión, limitaciones, captura real y las URLs públicas del repositorio, app y video. No reutilizar métricas del borrador anterior. Solo subir PDF a Cdigital.
Guion de 4:15: 0:00–0:40 problema; 0:40–1:25 fuente y tratamiento; 1:25–2:20 tres modelos, validación temporal y métricas; 2:20–3:40 abrir la app y mostrar simulación, evaluación y ranking; 3:40–4:15 conclusión y límites.
Una fuente original y tablas derivadas; confirmar con docente si exige múltiples fuentes independientes. No asumir causalidad, calibración o eficacia de campañas. Datos históricos, no usar como alertas actuales.
