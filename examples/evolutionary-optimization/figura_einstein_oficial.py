import os
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pillow_avif
from PIL import Image

from generadores import generar_objetivo, generar_base, sha256_array
from evolucion import ejecutar_evolucion

def main():
    ruta_einstein = "data/objetivos/einstein_oficial.avif"
    size = 64
    seed = 2026
    generations = 20000

    target_img = generar_objetivo("externa", size=size, seed=seed, ruta_externa=ruta_einstein)
    base_pixels = generar_base("uniforme_256", size=size, seed=seed)
    base_img = base_pixels.reshape((size, size))

    # Guardar versión escala de grises congelada como activo reproducible
    Image.fromarray(target_img).save("data/objetivos/einstein_64x64_gray.png")

    print(f"Ejecutando evolución sobre Einstein ({size}x{size}, {generations} gen, seed={seed})...")
    res = ejecutar_evolucion(
        base_pixels=base_pixels,
        target_img=target_img,
        generations=generations,
        operador="intercambio_simple",
        seed=seed,
        block_size_entropia=8,
        verbose_cada=5000,
    )

    os.makedirs("resultados", exist_ok=True)
    Image.fromarray(res["best_img"]).save("resultados/einstein_64x64_evolutiva.png")
    Image.fromarray(res["mapa_error"]).save("resultados/einstein_64x64_mapa_error.png")

    fig, axes = plt.subplots(1, 4, figsize=(16, 4.3))

    axes[0].imshow(base_img, cmap="gray", vmin=0, vmax=255)
    axes[0].set_title(f"(a) Base uniforme inicial\nH = {res['entropia_global_generada']:.3f} bits")
    axes[0].axis("off")

    axes[1].imshow(target_img, cmap="gray", vmin=0, vmax=255)
    axes[1].set_title(f"(b) Objetivo (Einstein)\nH = {res['entropia_global_objetivo']:.3f} bits")
    axes[1].axis("off")

    axes[2].imshow(res["best_img"], cmap="gray", vmin=0, vmax=255)
    axes[2].set_title(f"(c) Evolutiva (SSIM={res['best_ssim']:.4f})\nH = {res['entropia_global_generada']:.3f} bits")
    axes[2].axis("off")

    im = axes[3].imshow(res["mapa_error"], cmap="inferno", vmin=0, vmax=255)
    axes[3].set_title(f"(d) Mapa de error espacial\nMAE = {res['mae_final']:.2f}")
    axes[3].axis("off")

    plt.colorbar(im, ax=axes[3], fraction=0.046, pad=0.04)
    plt.suptitle(
        f"Lotería de Información: Reorganización conservativa (64x64) | Seed: {seed} | Hash base: {sha256_array(base_pixels)[:12]}",
        fontsize=11,
    )
    plt.tight_layout()
    plt.savefig("resultados/figura_1_einstein_64x64.png", dpi=300)
    plt.close(fig)

    with open("resultados/figura_1_einstein_metadatos.json", "w") as f:
        json.dump({
            "imagen_objetivo": "einstein_64x64_gray.png",
            "hash_objetivo_sha256": sha256_array(target_img),
            "hash_base_sha256": sha256_array(base_pixels),
            "hash_generada_sha256": sha256_array(res["best_img"]),
            "seed": seed,
            "generations": generations,
            "best_ssim": res["best_ssim"],
            "mae_final": res["mae_final"],
            "cota_ot_ssim": res["cota_ot_ssim"],
            "cota_ot_mae": res["cota_ot_mae"],
            "entropia_objetivo": res["entropia_global_objetivo"],
            "entropia_generada": res["entropia_global_generada"],
        }, f, indent=2)

    print(
        f"[LISTO] Figura Einstein guardada en resultados/figura_1_einstein_64x64.png | "
        f"SSIM: {res['best_ssim']:.4f} | MAE: {res['mae_final']:.2f} | Tiempo: {res['tiempo_segundos']:.1f}s"
    )

if __name__ == "__main__":
    main()
