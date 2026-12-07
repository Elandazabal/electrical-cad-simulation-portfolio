import numpy as np
from scipy.ndimage import uniform_filter
from scipy.stats import entropy
from skimage.metrics import structural_similarity as ssim
from skimage.util import view_as_blocks

def precalcular_objetivo_ssim(objetivo: np.ndarray, win_size: int = 7) -> dict:
    """Precalcula medias y varianzas locales del objetivo para evaluación ultrarrápida en lote."""
    h, w = objetivo.shape
    ws = min(win_size, h, w)
    if ws % 2 == 0:
        ws -= 1

    y = objetivo.astype(np.float64)
    mu_y = uniform_filter(y, size=ws, mode="reflect")
    mu_y_sq = mu_y * mu_y
    sigma_y_sq = np.maximum(0.0, uniform_filter(y * y, size=ws, mode="reflect") - mu_y_sq)

    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2

    return {
        "y": y,
        "mu_y": mu_y,
        "mu_y_sq": mu_y_sq,
        "sigma_y_sq": sigma_y_sq,
        "win_size": ws,
        "c1": c1,
        "c2": c2,
    }

def calcular_ssim_lote(poblacion_imgs: np.ndarray, cache_obj: dict) -> np.ndarray:
    """
    Calcula el SSIM de toda una población (P, H, W) de forma vectorizada.
    Devuelve un vector 1D de tamaño P.
    """
    ws = cache_obj["win_size"]
    y = cache_obj["y"]
    mu_y = cache_obj["mu_y"]
    mu_y_sq = cache_obj["mu_y_sq"]
    sigma_y_sq = cache_obj["sigma_y_sq"]
    c1 = cache_obj["c1"]
    c2 = cache_obj["c2"]

    x = poblacion_imgs.astype(np.float64)
    # Filtrar solo en los ejes espaciales (1, 2), manteniendo intacto el eje de población (0)
    mu_x = uniform_filter(x, size=(1, ws, ws), mode="reflect")
    mu_x_sq = mu_x * mu_x
    mu_xy = mu_x * mu_y

    sigma_x_sq = np.maximum(0.0, uniform_filter(x * x, size=(1, ws, ws), mode="reflect") - mu_x_sq)
    sigma_xy = uniform_filter(x * y, size=(1, ws, ws), mode="reflect") - mu_xy

    num = (2.0 * mu_xy + c1) * (2.0 * sigma_xy + c2)
    den = (mu_x_sq + mu_y_sq + c1) * (sigma_x_sq + sigma_y_sq + c2)
    ssim_maps = num / den

    # Recorte de bordes equivalente a crop=True en skimage
    pad = ws // 2
    if pad > 0 and ssim_maps.shape[1] > 2 * pad and ssim_maps.shape[2] > 2 * pad:
        ssim_maps = ssim_maps[:, pad:-pad, pad:-pad]

    return np.mean(ssim_maps, axis=(1, 2))

def calcular_ssim(candidata: np.ndarray, objetivo: np.ndarray) -> float:
    """Cálculo exacto de referencia con scikit-image para el reporte final."""
    h, w = objetivo.shape
    win_size = min(7, h, w)
    if win_size % 2 == 0:
        win_size -= 1
    return float(ssim(candidata, objetivo, data_range=255, win_size=win_size))

def calcular_mae(candidata: np.ndarray, objetivo: np.ndarray) -> float:
    return float(np.mean(np.abs(candidata.astype(np.float32) - objetivo.astype(np.float32))))

def porcentaje_coincidencia_exacta(candidata: np.ndarray, objetivo: np.ndarray) -> float:
    return float(np.mean(candidata == objetivo) * 100.0)

def entropia_global(img: np.ndarray) -> float:
    hist, _ = np.histogram(img, bins=256, range=(0, 256))
    probs = hist / hist.sum()
    probs = probs[probs > 0]
    return float(entropy(probs, base=2))

def entropia_local_bloques(img: np.ndarray, block_size: int = 4) -> np.ndarray:
    h, w = img.shape
    if h % block_size != 0 or w % block_size != 0:
        raise ValueError(f"El tamaño de imagen ({h}x{w}) debe ser divisible por block_size ({block_size}).")
    blocks = view_as_blocks(img, block_shape=(block_size, block_size))
    mapa = np.zeros((blocks.shape[0], blocks.shape[1]), dtype=np.float64)
    for i in range(blocks.shape[0]):
        for j in range(blocks.shape[1]):
            mapa[i, j] = entropia_global(blocks[i, j])
    return mapa

def mapa_error_absoluto(candidata: np.ndarray, objetivo: np.ndarray) -> np.ndarray:
    return np.abs(candidata.astype(np.int16) - objetivo.astype(np.int16)).astype(np.uint8)

def cota_transporte_optimo(base_pixels: np.ndarray, objetivo: np.ndarray) -> dict:
    """
    Calcula la permutación exacta que minimiza la distancia L1/L2 píxel a píxel
    (emparejamiento por cuantiles/ordenamiento de intensidades).
    """
    h, w = objetivo.shape
    obj_flat = objetivo.flatten()
    orden_base = np.argsort(base_pixels)
    orden_obj = np.argsort(obj_flat)

    img_optima_flat = np.empty_like(base_pixels)
    img_optima_flat[orden_obj] = base_pixels[orden_base]
    img_optima = img_optima_flat.reshape((h, w))

    return {
        "img_optima": img_optima,
        "ssim_optimo_l1": calcular_ssim(img_optima, objetivo),
        "mae_minimo_posible": calcular_mae(img_optima, objetivo),
    }
