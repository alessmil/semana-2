#!/usr/bin/env python3
"""
Grafica datos de material particulado PM10.

Uso:
    python graficar_pm10.py                      # usa datos de ejemplo
    python graficar_pm10.py datos.csv            # usa tu archivo CSV / Excel
    python graficar_pm10.py datos.csv --fecha "Fecha" --pm10 "PM10" --salida pm10.png

El archivo debe tener una columna de fecha/hora y una columna con la
concentración de PM10 en µg/m³. Si no se indican los nombres, el script
intenta detectarlas automáticamente.

Genera una figura con:
  1. Serie horaria con la media móvil de 24 h.
  2. Promedio diario comparado con los límites de 24 h
     (ECA Perú: 100 µg/m³ y guía OMS 2021: 45 µg/m³).
  3. Perfil horario promedio (ciclo diario).
"""

import argparse
import sys
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ECA_PERU_24H = 100  # µg/m³, D.S. N.° 003-2017-MINAM
OMS_24H = 45        # µg/m³, guía OMS 2021


def datos_ejemplo(dias: int = 30) -> pd.DataFrame:
    """Genera una serie horaria sintética de PM10 para probar el script."""
    rng = np.random.default_rng(42)
    fechas = pd.date_range("2026-01-01", periods=dias * 24, freq="h")
    hora = fechas.hour.to_numpy()
    # Dos picos al día (tráfico de la mañana y de la tarde) + ruido
    ciclo = 25 * np.exp(-((hora - 8) ** 2) / 8) + 20 * np.exp(-((hora - 19) ** 2) / 10)
    tendencia = 15 * np.sin(np.arange(len(fechas)) / (24 * 5))
    pm10 = 55 + ciclo + tendencia + rng.normal(0, 12, len(fechas))
    return pd.DataFrame({"fecha": fechas, "pm10": np.clip(pm10, 5, None)})


def leer_datos(ruta: Path) -> pd.DataFrame:
    if ruta.suffix.lower() in (".xlsx", ".xls"):
        return pd.read_excel(ruta)
    # sep=None detecta automáticamente coma, punto y coma o tabulación
    return pd.read_csv(ruta, sep=None, engine="python")


def detectar_columna(df: pd.DataFrame, claves: list[str]) -> str | None:
    for col in df.columns:
        nombre = str(col).lower().replace(" ", "").replace("_", "")
        if any(c in nombre for c in claves):
            return col
    return None


def preparar(df: pd.DataFrame, col_fecha: str | None, col_pm10: str | None) -> pd.Series:
    col_fecha = col_fecha or detectar_columna(df, ["fecha", "date", "time", "hora"]) or df.columns[0]
    col_pm10 = col_pm10 or detectar_columna(df, ["pm10"]) or df.columns[1]
    print(f"Columna de fecha: '{col_fecha}' | Columna PM10: '{col_pm10}'")

    serie = pd.Series(
        pd.to_numeric(df[col_pm10], errors="coerce").to_numpy(),
        index=pd.to_datetime(df[col_fecha], errors="coerce", dayfirst=True),
        name="PM10",
    )
    serie = serie[serie.index.notna()].sort_index()
    serie = serie[serie >= 0]  # descarta valores negativos (errores de medición)
    if serie.dropna().empty:
        sys.exit("No se encontraron datos válidos de PM10.")
    return serie


def graficar(serie: pd.Series, titulo: str, salida: Path, mostrar: bool) -> None:
    diario = serie.resample("D").mean().dropna()
    movil = serie.rolling("24h", min_periods=18).mean()
    perfil = serie.groupby(serie.index.hour).agg(["mean", "std"])

    fig, ejes = plt.subplots(3, 1, figsize=(12, 11), constrained_layout=True)
    fig.suptitle(titulo, fontsize=15, fontweight="bold")

    # 1) Serie horaria
    ax = ejes[0]
    ax.plot(serie.index, serie, color="#9bb7d4", lw=0.8, label="PM10 horario")
    ax.plot(movil.index, movil, color="#1f4e79", lw=2, label="Media móvil 24 h")
    ax.set_ylabel("PM10 (µg/m³)")
    ax.set_title("Serie de tiempo")
    ax.legend(loc="upper right")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d/%m"))

    # 2) Promedio diario vs. límites
    ax = ejes[1]
    colores = np.where(diario > ECA_PERU_24H, "#c0392b",
                       np.where(diario > OMS_24H, "#e69f00", "#2e8b57"))
    ax.bar(diario.index, diario, color=colores, width=0.8)
    ax.axhline(ECA_PERU_24H, color="#c0392b", ls="--", lw=1.5, label=f"ECA Perú 24 h ({ECA_PERU_24H})")
    ax.axhline(OMS_24H, color="#e69f00", ls="--", lw=1.5, label=f"Guía OMS 24 h ({OMS_24H})")
    ax.set_ylabel("PM10 (µg/m³)")
    excedencias = int((diario > ECA_PERU_24H).sum())
    ax.set_title(f"Promedio diario — {excedencias} de {len(diario)} días superan el ECA")
    ax.legend(loc="upper right")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d/%m"))

    # 3) Ciclo diario
    ax = ejes[2]
    ax.plot(perfil.index, perfil["mean"], marker="o", color="#1f4e79", label="Promedio")
    ax.fill_between(perfil.index, perfil["mean"] - perfil["std"], perfil["mean"] + perfil["std"],
                    color="#1f4e79", alpha=0.15, label="± 1 desv. estándar")
    ax.set_xticks(range(0, 24, 2))
    ax.set_xlabel("Hora del día")
    ax.set_ylabel("PM10 (µg/m³)")
    ax.set_title("Perfil horario promedio")
    ax.legend(loc="upper right")

    for ax in ejes:
        ax.grid(alpha=0.3)
        ax.set_ylim(bottom=0)

    fig.savefig(salida, dpi=150)
    print(f"Gráfico guardado en: {salida}")

    print("\nResumen PM10 (µg/m³)")
    print(f"  Periodo : {serie.index.min():%d/%m/%Y} – {serie.index.max():%d/%m/%Y}")
    print(f"  Media   : {serie.mean():.1f}")
    print(f"  Máximo  : {serie.max():.1f} ({serie.idxmax():%d/%m/%Y %H:%M})")
    print(f"  Mínimo  : {serie.min():.1f}")
    print(f"  Días > ECA Perú ({ECA_PERU_24H}): {excedencias}")
    print(f"  Días > guía OMS ({OMS_24H}): {int((diario > OMS_24H).sum())}")

    if mostrar:
        plt.show()


def main() -> None:
    p = argparse.ArgumentParser(description="Grafica datos de PM10.")
    p.add_argument("archivo", nargs="?", help="CSV o Excel con los datos (opcional)")
    p.add_argument("--fecha", help="Nombre de la columna de fecha/hora")
    p.add_argument("--pm10", help="Nombre de la columna de PM10")
    p.add_argument("--titulo", default="Concentración de PM10")
    p.add_argument("--salida", default="pm10.png", help="Archivo de imagen de salida")
    p.add_argument("--mostrar", action="store_true", help="Abrir la ventana del gráfico")
    args = p.parse_args()

    if args.archivo:
        df = leer_datos(Path(args.archivo))
    else:
        print("No se indicó archivo: usando datos de ejemplo.")
        df = datos_ejemplo()

    serie = preparar(df, args.fecha, args.pm10)
    graficar(serie, args.titulo, Path(args.salida), args.mostrar)


if __name__ == "__main__":
    main()
