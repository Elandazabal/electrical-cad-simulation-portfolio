import os
import json
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

from generadores import generar_objetivo, generar_base, sha256_array
from evolucion import ejecutar_evolucion

def correr_experimento(
    nombre_exp: str,
    objetivo_nombre: str,
    tipo_base: str,
    size: int = 16,
    generations: int = 15000,
    population_size: int = 30,
    elite_size: int = 4,
    mutation_rate: float = 0.2,
    seed: int = 42,
    ruta_externa: str = None,
):
    dir_trazas = os.path.join("resultados", "trazas", nombre_exp)
    dir_imgs = os.path.join("resultados", "imagenes", nombre_exp)
    dir_objs = os.path.join("data", "objetivos")
    os.makedirs(dir_trazas, exist_ok=True)
    os.makedirs(dir_imgs, exist_ok=True)
    os.makedirs(dir_objs, exist_ok=True)

    target_img = generar_objetivo(objetivo_nombre, size=size, seed=seed, ruta_externa=ruta_externa)
    base_pixels = generar_base(tipo_base, size=size, seed=seed, target_ref=target_img)

    # Guardar objetivo reconstruido para trazabilidad visual
    Image.fromarray(target_img).save(os.path.join(dir_objs, f"{objetivo_nombre}_{size}x{size}.png"))

    res = ejecutar_evolucion(
        base_pixels=base_pixels,
        target_img=target_img,
        generations=generations,
        population_size=population_size,
        elite_size=elite_size,
        mutation_rate=mutation_rate,
        seed=seed,
        block_size_entropia=max(2, size // 4),
    )

    # Guardar imágenes finales y mapa de error
    Image.fromarray(res["best_img"]).save(os.path.join(dir_imgs, "generada_final.png"))
    Image.fromarray(res["mapa_error"]).save(os.path.join(dir_imgs, "mapa_error.png"))

    # Guardar curva CSV
    csv_path = os.path.join(dir_trazas, "curva_evolucion.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["generacion", "mejor_ssim", "media_ssim"])
        for g, (b_s, m_s) in enumerate(zip(res["curva_mejor_ssim"], res["curva_media_ssim"])):
            writer.writerow([g, f"{b_s:.6f}", f"{m_s:.6f}"])

    # Guardar metadatos y hashes
    metadatos = {
        "experimento": nombre_exp,
        "objetivo": objetivo_nombre,
        "tipo_base": tipo_base,
        "size": size,
        "generations": generations,
        "population_size": population_size,
        "elite_size": elite_size,
        "mutation_rate": mutation_rate,
        "seed": seed,
        "hash_objetivo_sha256": sha256_array(target_img),
        "hash_base_sha256": sha256_array(base_pixels),
        "hash_generada_sha256": sha256_array(res["best_img"]),
        "conservacion_intensidades": res["conservacion_intensidades"],
        "best_ssim": res["best_ssim"],
        "mae_final": res["mae_final"],
        "coincidencia_exacta_pct": res["coincidencia_exacta_pct"],
        "entropia_global_objetivo": res["entropia_global_objetivo"],
        "entropia_global_generada": res["entropia_global_generada"],
        "tiempo_segundos": res["tiempo_segundos"],
        "generacion_umbral": {str(k): v for k, v in res["generacion_umbral"].items()},
    }
    with open(os.path.join(dir_trazas, "resumen_experimento.json"), "w") as f:
        json.dump(metadatos, f, indent=2)

    # Panel resumen visual
    fig, axes = plt.subplots(1, 4, figsize=(15, 4))
    axes[0].plot(res["curva_mejor_ssim"], label="Mejor SSIM", color="navy")
    axes[0].plot(res["curva_media_ssim"], label="Media población", color="skyblue", alpha=0.8)
    axes[0].set_title("Curva de evolución")
    axes[0].set_xlabel("Generación")
    axes[0].set_ylabel("SSIM")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].imshow(target_img, cmap="gray", vmin=0, vmax=255)
    axes[1].set_title(f"Objetivo ({objetivo_nombre})\nH={res['entropia_global_objetivo']:.3f} bits")
    axes[1].axis("off")

    axes[2].imshow(res["best_img"], cmap="gray", vmin=0, vmax=255)
    axes[2].set_title(f"Generada (SSIM={res['best_ssim']:.4f})\nH={res['entropia_global_generada']:.3f} bits")
    axes[2].axis("off")

    axes[3].imshow(res["mapa_error"], cmap="inferno", vmin=0, vmax=255)
    axes[3].set_title(f"Mapa de error\nMAE={res['mae_final']:.2f}")
    axes[3].axis("off")

    plt.suptitle(f"{nombre_exp} | Base: {tipo_base} | Seed: {seed} | Hash: {metadatos['hash_base_sha256'][:12]}", fontsize=10)
    plt.tight_layout()
    plt.savefig(os.path.join(dir_imgs, "panel_resumen.png"), dpi=150)
    plt.close(fig)

    print(f"[OK] {nombre_exp} -> SSIM: {res['best_ssim']:.4f} | MAE: {res['mae_final']:.2f} | Tiempo: {res['tiempo_segundos']:.2f}s")

if __name__ == "__main__":
    # Batería inicial de prueba (Sección 7.3)
    correr_experimento("exp01_ajedrez_binaria", "tablero_ajedrez", "binaria_equilibrada", size=16, generations=10000, seed=101)
    correr_experimento("exp02_mitad_binaria", "mitad_vertical", "binaria_equilibrada", size=16, generations=10000, seed=101)
    correr_experimento("exp03_ajedrez_uniforme256", "tablero_ajedrez", "uniforme_256", size=16, generations=10000, seed=101)
    correr_experimento("exp04_retrato_control_64", "retrato_control", "uniforme_256", size=64, generations=25000, seed=101)
