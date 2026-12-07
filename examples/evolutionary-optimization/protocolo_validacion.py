import os
import json
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

from generadores import generar_objetivo, generar_base, sha256_array
from evolucion import ejecutar_evolucion

SEMILLAS_DEFAULT = [101, 202, 303, 404, 505]

def ejecutar_condicion_multisemilla(
    id_condicion: str,
    objetivo_nombre: str,
    tipo_base: str,
    size: int = 16,
    generations: int = 10000,
    operador: str = "intercambio_simple",
    semillas: list = SEMILLAS_DEFAULT,
) -> dict:
    dir_cond = os.path.join("resultados", "protocolo_v1", id_condicion)
    os.makedirs(dir_cond, exist_ok=True)

    ssims, maes, exactos, tiempos = [], [], [], []
    curvas_todas = []
    mejor_global = {"ssim": -1.0, "res": None, "seed": None, "target": None}

    for seed in semillas:
        target_img = generar_objetivo(objetivo_nombre, size=size, seed=seed)
        base_pixels = generar_base(tipo_base, size=size, seed=seed, target_ref=target_img)

        res = ejecutar_evolucion(
            base_pixels=base_pixels,
            target_img=target_img,
            generations=generations,
            operador=operador,
            seed=seed,
            block_size_entropia=max(2, size // 4),
        )

        assert res["conservacion_intensidades"], f"¡Violación de conservación en {id_condicion} seed {seed}!"

        ssims.append(res["best_ssim"])
        maes.append(res["mae_final"])
        exactos.append(res["coincidencia_exacta_pct"])
        tiempos.append(res["tiempo_segundos"])
        curvas_todas.append(res["curva_mejor_ssim"])

        # Guardar traza individual
        with open(os.path.join(dir_cond, f"seed_{seed}.json"), "w") as f:
            json.dump({
                "id_condicion": id_condicion,
                "seed": seed,
                "hash_objetivo": sha256_array(target_img),
                "hash_base": sha256_array(base_pixels),
                "hash_generada": sha256_array(res["best_img"]),
                "best_ssim": res["best_ssim"],
                "mae_final": res["mae_final"],
                "coincidencia_exacta_pct": res["coincidencia_exacta_pct"],
                "cota_ot_ssim": res["cota_ot_ssim"],
                "cota_ot_mae": res["cota_ot_mae"],
                "tiempo_segundos": res["tiempo_segundos"],
                "generacion_umbral": {str(k): v for k, v in res["generacion_umbral"].items()},
            }, f, indent=2)

        if res["best_ssim"] > mejor_global["ssim"]:
            mejor_global = {"ssim": res["best_ssim"], "res": res, "seed": seed, "target": target_img}

    # Guardar gráficos comparativos de la mejor corrida (Objetivo vs Generada vs Cota Transporte Óptimo)
    m_res = mejor_global["res"]
    curvas_np = np.array(curvas_todas)
    media_curva = np.mean(curvas_np, axis=0)
    std_curva = np.std(curvas_np, axis=0)

    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    gens = np.arange(generations)
    axes[0].plot(gens, media_curva, color="navy", label="Media SSIM")
    axes[0].fill_between(gens, media_curva - std_curva, media_curva + std_curva, color="navy", alpha=0.2, label="±1 DE")
    axes[0].axhline(m_res["cota_ot_ssim"], color="crimson", linestyle="--", label=f"Cota OT ({m_res['cota_ot_ssim']:.3f})")
    axes[0].set_title(f"Convergencia ({len(semillas)} semillas)")
    axes[0].set_xlabel("Generación")
    axes[0].set_ylabel("SSIM")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8)

    axes[1].imshow(mejor_global["target"], cmap="gray", vmin=0, vmax=255)
    axes[1].set_title(f"Objetivo: {objetivo_nombre}\nH={m_res['entropia_global_objetivo']:.2f} bits")
    axes[1].axis("off")

    axes[2].imshow(m_res["best_img"], cmap="gray", vmin=0, vmax=255)
    axes[2].set_title(f"Mejor Evolutiva (seed {mejor_global['seed']})\nSSIM={m_res['best_ssim']:.4f} | MAE={m_res['mae_final']:.1f}")
    axes[2].axis("off")

    axes[3].imshow(m_res["img_cota_ot"], cmap="gray", vmin=0, vmax=255)
    axes[3].set_title(f"Cota Transporte Óptimo (L1)\nSSIM={m_res['cota_ot_ssim']:.4f} | MAE={m_res['cota_ot_mae']:.1f}")
    axes[3].axis("off")

    plt.suptitle(f"{id_condicion} | Base: {tipo_base} | Operador: {operador}", fontsize=11)
    plt.tight_layout()
    plt.savefig(os.path.join(dir_cond, "comparativa_consolidada.png"), dpi=150)
    plt.close(fig)

    resumen = {
        "id_condicion": id_condicion,
        "objetivo": objetivo_nombre,
        "tipo_base": tipo_base,
        "size": size,
        "generations": generations,
        "operador": operador,
        "n_semillas": len(semillas),
        "ssim_media": float(np.mean(ssims)),
        "ssim_std": float(np.std(ssims)),
        "mae_media": float(np.mean(maes)),
        "mae_std": float(np.std(maes)),
        "exacto_pct_media": float(np.mean(exactos)),
        "cota_ot_ssim": float(m_res["cota_ot_ssim"]),
        "cota_ot_mae": float(m_res["cota_ot_mae"]),
        "tiempo_medio_s": float(np.mean(tiempos)),
    }
    print(
        f"[OK] {id_condicion:28s} | SSIM: {resumen['ssim_media']:.4f} ± {resumen['ssim_std']:.4f} "
        f"(OT: {resumen['cota_ot_ssim']:.4f}) | MAE: {resumen['mae_media']:5.2f} | t: {resumen['tiempo_medio_s']:.2f}s/corrida"
    )
    return resumen

if __name__ == "__main__":
    bateria = [
        # 1. Controles binarios vs uniforme (16x16)
        ("01_ajedrez_binaria", "tablero_ajedrez", "binaria_equilibrada", 16, 8000, "intercambio_simple"),
        ("02_mitad_binaria", "mitad_vertical", "binaria_equilibrada", 16, 8000, "intercambio_simple"),
        ("03_ajedrez_uniforme", "tablero_ajedrez", "uniforme_256", 16, 8000, "intercambio_simple"),
        ("04_mitad_uniforme", "mitad_vertical", "uniforme_256", 16, 8000, "intercambio_simple"),
        # 2. Formas geométricas simples (Sección 7.3)
        ("05_diagonal_binaria", "diagonal", "binaria_equilibrada", 16, 8000, "intercambio_simple"),
        ("06_circulo_uniforme", "circulo", "uniforme_256", 16, 8000, "intercambio_simple"),
        ("07_cruz_uniforme", "cruz", "uniforme_256", 16, 8000, "intercambio_simple"),
        ("08_gradiente_uniforme", "gradiente", "uniforme_256", 16, 8000, "intercambio_simple"),
        # 3. Control negativo de ruido aleatorio (Sección 7.3)
        ("09_ruido_control", "ruido_uniforme", "uniforme_256", 16, 8000, "intercambio_simple"),
        # 4. Imagen compleja (64x64): comparación operador simple vs mutación por bloques
        ("10_retrato64_simple", "retrato_control", "uniforme_256", 64, 15000, "intercambio_simple"),
        ("11_retrato64_bloques", "retrato_control", "uniforme_256", 64, 15000, "mutacion_bloques"),
    ]

    resultados_globales = []
    for cfg in bateria:
        res = ejecutar_condicion_multisemilla(*cfg)
        resultados_globales.append(res)

    os.makedirs("resultados", exist_ok=True)
    with open("resultados/tabla_consolidada.json", "w") as f:
        json.dump(resultados_globales, f, indent=2)

    csv_path = "resultados/tabla_consolidada.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(resultados_globales[0].keys()))
        writer.writeheader()
        writer.writerows(resultados_globales)

    print("\nBatería completa finalizada. Resultados guardados en resultados/tabla_consolidada.csv")
