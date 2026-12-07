import time
import numpy as np
from metricas import (
    precalcular_objetivo_ssim,
    calcular_ssim_lote,
    calcular_ssim,
    calcular_mae,
    porcentaje_coincidencia_exacta,
    entropia_global,
    entropia_local_bloques,
    mapa_error_absoluto,
    cota_transporte_optimo,
)

def ejecutar_evolucion(
    base_pixels: np.ndarray,
    target_img: np.ndarray,
    generations: int = 10000,
    population_size: int = 30,
    elite_size: int = 4,
    mutation_rate: float = 0.2,
    operador: str = "intercambio_simple",
    seed: int = 42,
    umbrales: tuple = (0.50, 0.70, 0.80, 0.90),
    block_size_entropia: int = 4,
    verbose_cada: int = 0,
) -> dict:
    rng = np.random.default_rng(seed)
    h, w = target_img.shape
    n_pixels = h * w

    # Población como matriz 2D (population_size, n_pixels) para indexación directa
    population = np.array([rng.permutation(n_pixels) for _ in range(population_size)], dtype=np.int32)
    cache_obj = precalcular_objetivo_ssim(target_img)

    best_score = -1.0
    best_ind = None
    best_img = base_pixels.reshape((h, w)).copy()

    curva_mejor_ssim = []
    curva_media_ssim = []
    generacion_umbral = {u: None for u in umbrales}

    t_inicio = time.perf_counter()

    for gen in range(generations):
        # Evaluar toda la población en un solo paso vectorizado
        poblacion_imgs = base_pixels[population].reshape((population_size, h, w))
        scores = calcular_ssim_lote(poblacion_imgs, cache_obj)

        idx_max = int(np.argmax(scores))
        max_gen_score = float(scores[idx_max])

        if max_gen_score > best_score:
            best_score = max_gen_score
            best_ind = population[idx_max].copy()
            best_img = poblacion_imgs[idx_max].copy()

        for u in umbrales:
            if generacion_umbral[u] is None and best_score >= u:
                generacion_umbral[u] = gen

        curva_mejor_ssim.append(best_score)
        curva_media_ssim.append(float(np.mean(scores)))

        if verbose_cada > 0 and (gen + 1) % verbose_cada == 0:
            print(f"   Gen {gen + 1}/{generations} | Mejor SSIM: {best_score:.4f}")

        # Selección elitista
        orden = np.argsort(scores)[::-1]
        elites = population[orden[:elite_size]]

        new_population = np.empty_like(population)
        new_population[:elite_size] = elites

        # Reproducción y mutación
        padres_idx = rng.integers(0, elite_size, size=population_size - elite_size)
        hijos = elites[padres_idx].copy()
        mascara_mutacion = rng.random(size=len(hijos)) < mutation_rate

        for idx_h in np.where(mascara_mutacion)[0]:
            if operador == "intercambio_simple":
                i, j = rng.choice(n_pixels, size=2, replace=False)
                hijos[idx_h, i], hijos[idx_h, j] = hijos[idx_h, j], hijos[idx_h, i]

            elif operador == "mutacion_bloques":
                # Intercambia dos parches cuadrados de tamaño adaptativo
                progreso = gen / max(1, generations)
                max_k = max(2, h // 4)
                k = max(1, int(round(max_k * (1.0 - progreso))))
                if k == 1:
                    i, j = rng.choice(n_pixels, size=2, replace=False)
                    hijos[idx_h, i], hijos[idx_h, j] = hijos[idx_h, j], hijos[idx_h, i]
                else:
                    grid = hijos[idx_h].reshape((h, w))
                    r1, c1 = int(rng.integers(0, h - k + 1)), int(rng.integers(0, w - k + 1))
                    r2, c2 = int(rng.integers(0, h - k + 1)), int(rng.integers(0, w - k + 1))
                    # Evitar solapamiento para preservar estrictamente la permutación
                    if abs(r1 - r2) >= k or abs(c1 - c2) >= k:
                        bloque1 = grid[r1:r1 + k, c1:c1 + k].copy()
                        grid[r1:r1 + k, c1:c1 + k] = grid[r2:r2 + k, c2:c2 + k]
                        grid[r2:r2 + k, c2:c2 + k] = bloque1
                        hijos[idx_h] = grid.flatten()
                    else:
                        i, j = rng.choice(n_pixels, size=2, replace=False)
                        hijos[idx_h, i], hijos[idx_h, j] = hijos[idx_h, j], hijos[idx_h, i]
            else:
                raise ValueError(f"Operador no reconocido: {operador}")

        new_population[elite_size:] = hijos
        population = new_population

    tiempo_total = time.perf_counter() - t_inicio

    # Recalcular métrica exacta oficial de skimage y cota de transporte óptimo
    ssim_oficial = calcular_ssim(best_img, target_img)
    cota_ot = cota_transporte_optimo(base_pixels, target_img)
    conservacion_exacta = bool(np.array_equal(np.sort(base_pixels), np.sort(best_img.flatten())))

    return {
        "best_img": best_img,
        "best_permutation": best_ind,
        "best_ssim": float(ssim_oficial),
        "mae_final": calcular_mae(best_img, target_img),
        "coincidencia_exacta_pct": porcentaje_coincidencia_exacta(best_img, target_img),
        "entropia_global_objetivo": entropia_global(target_img),
        "entropia_global_generada": entropia_global(best_img),
        "entropia_local_generada": entropia_local_bloques(best_img, block_size=block_size_entropia),
        "mapa_error": mapa_error_absoluto(best_img, target_img),
        "cota_ot_ssim": float(cota_ot["ssim_optimo_l1"]),
        "cota_ot_mae": float(cota_ot["mae_minimo_posible"]),
        "img_cota_ot": cota_ot["img_optima"],
        "conservacion_intensidades": conservacion_exacta,
        "tiempo_segundos": float(tiempo_total),
        "generacion_umbral": generacion_umbral,
        "curva_mejor_ssim": curva_mejor_ssim,
        "curva_media_ssim": curva_media_ssim,
    }
