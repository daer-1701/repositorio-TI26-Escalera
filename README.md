# Detección de fraude bancario
David Andrés Escalera Rocha · LI22 · Universidad del Valle

[Informe](docs/informe_final.pdf) · [Presentación](docs/presentacion.pdf) · [Guía de defensa](docs/guia_defensa.pdf)

## Reproducir
Usar Python 3.12 en un entorno virtual. Desde la raíz ejecutar:

    python -m pip install -r requirements.txt

Obtener train_transaction.csv de [IEEE-CIS Fraud Detection](https://www.kaggle.com/competitions/ieee-fraud-detection/data) respetando sus condiciones. Guardarlo como único CSV dentro de data/raw/train_transaction.csv.zip. El ZIP y los archivos intermedios locales se excluyen de Git por privacidad y tamaño.

Ejecutar python proyecto.py o abrir jupyter lab y ejecutar los seis notebooks en orden desde 01 hasta 06. Los gráficos y la comparación se guardan en data/processed. Usar únicamente los pickle generados localmente.

## Defensa
1. Mostrar el desbalance en 01 y explicar el corte temporal de 02.
2. Ejecutar 03 y comparar los dos umbrales. Bajar el corte recuperó 892 fraudes adicionales.
3. En 04 mostrar por qué el ruido tiene menor tasa de fraude. La etiqueta interviene después del agrupamiento.
4. En 05 explicar cómo verificar reduce el cupo y en 06 contrastar con aprobar todo. La recompensa es simulada y no representa dinero real.
