import streamlit as st

st.title("Metodología")
st.write(
    "La metodología se diseñó para comparar el reconocimiento en dos estilos "
    "visuales distintos: caracteres impresos y caracteres escritos a mano. "
    "Mantener ambos dominios separados durante los experimentos permite medir "
    "no solo qué tan bien clasifica cada modelo imágenes parecidas a las de su "
    "entrenamiento, sino también cuánto se degrada cuando cambia el estilo."
)

st.subheader("Fuentes de datos y estrategia de partición")
st.markdown(
    """
El conjunto impreso contiene **4.000 imágenes**: para cada una de las 20 clases
se generan 100 renders base y dos variantes por render, usando 14 fuentes Noto
CJK. Las variantes aplican cambios moderados de escala, rotación, grosor,
desenfoque, ruido y polaridad. Este diseño produce ejemplos controlados y
reproducibles, pero no pretende representar toda la diversidad de la escritura
impresa real.

El conjunto manuscrito procede del subconjunto de **CASIA-HWDB** filtrado a las
mismas 20 clases. La partición oficial aporta 9.816 muestras de entrenamiento
y 2.829 de prueba. Para obtener validación sin mezclar escrituras, se reserva
el 15 % de los escritores del bloque oficial de entrenamiento: el resultado es
8.334 imágenes para entrenar y 1.482 para validar.

En las imágenes impresas, las dos variantes de un mismo render comparten un
identificador de grupo. En CASIA, el grupo corresponde al escritor. Los splits
se construyen de manera que un grupo no aparezca en más de una partición; así
se reduce el riesgo de que el modelo vea durante el entrenamiento una variante
demasiado parecida a una imagen de evaluación. Los datos combinados unen las
particiones correspondientes de ambas fuentes. Durante el ajuste, los pesos
equilibran la contribución total de las fuentes sin descartar muestras.
"""
)

st.subheader("Preparación de una imagen")
st.write(
    "Antes de extraer características, cada entrada pasa por una secuencia "
    "común de normalización. La imagen se convierte a escala de grises y a "
    "intensidades de 8 bits; el umbral de Otsu separa trazo y fondo, y la "
    "polaridad se ajusta para que el trazo quede blanco. Después se aplica "
    "limpieza morfológica, se localiza el contenido, se recorta y se agrega "
    "margen. Finalmente, el carácter se redimensiona a 64 × 64 píxeles y se "
    "centra por su centro de masa. Usar el mismo procedimiento en entrenamiento "
    "e inferencia es importante: si una imagen se representa de otra forma, el "
    "clasificador recibe características que no corresponden a las que aprendió."
)
st.code(
    """
Imagen de entrada
    -> escala de grises y normalización
    -> umbral Otsu + polaridad de trazo uniforme
    -> limpieza morfológica + recorte del carácter
    -> padding, redimensionado 64x64 y centrado
    -> descriptor HOG (o píxeles para las comparaciones)
    -> StandardScaler
    -> PCA opcional
    -> clasificador (SVM, KNN, regresión logística o Random Forest)
    -> ranking de clases y evaluación
""".strip(),
    language="text",
)

st.subheader("Representaciones, reducción y clasificación")
st.markdown(
    """
Se evaluaron dos formas de describir cada imagen. La representación de píxeles
aplana las intensidades de la imagen en un vector, mientras que **HOG**
(Histogram of Oriented Gradients) resume la dirección y magnitud de los bordes
locales. Con imágenes de 64 × 64, el descriptor HOG usado aquí produce 1.764
valores. Los píxeles sirven como línea base directa; HOG permite comprobar si
resumir la estructura de los trazos ayuda a distinguir caracteres visualmente
parecidos.

Las características se estandarizan antes de entrenar. Cuando el experimento
lo requiere, **PCA** transforma el vector a un espacio de menor dimensión; el
número de componentes se varía para observar el equilibrio entre compresión y
desempeño. Sobre estas representaciones se comparan SVM con kernel RBF, KNN,
regresión logística y Random Forest. Los tres modelos que usa la aplicación
emplean HOG, PCA con 64 componentes y SVM.

Las métricas responden preguntas diferentes. Accuracy expresa la fracción
total de predicciones correctas. Macro-F1 promedia el F1 de las clases dando
el mismo peso a cada carácter, por lo que permite observar el rendimiento sin
que las clases más numerosas dominen el resumen. Top-3 accuracy considera
correcta una predicción si la etiqueta real aparece entre las tres opciones
mejor puntuadas.
"""
)

st.subheader("Plan experimental")
st.markdown(
    """
Los experimentos **E0–E3** estudian primero el dominio impreso: establecen una
línea base con píxeles, comparan píxeles con HOG, barren el número de
componentes PCA y contrastan clasificadores. Luego **E4** mide el desempeño
dentro del dominio manuscrito. **E5** evalúa las dos direcciones de transferencia
entre dominios, lo que permite comprobar si el cambio de impreso a manuscrito
es igual de difícil que el cambio inverso. **E6** estudia el entrenamiento
combinado y distintas estrategias de ponderación; finalmente, **E7** reúne una
comparación final entre los escenarios impreso, manuscrito y combinado.

Los resultados y matrices de confusión se guardan como artefactos para poder
inspeccionarlos desde la página correspondiente de la aplicación.
"""
)

st.caption(
    "CASIA-HWDB se utiliza con fines académicos y sus imágenes no se redistribuyen. "
    "Las puntuaciones SVM de inferencia ordenan las alternativas, pero no son "
    "probabilidades calibradas."
)
