import hashlib
import numpy as np
from PIL import Image
from skimage import data, transform

def sha256_array(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()

def generar_objetivo(nombre: str, size: int = 16, seed: int = 42, ruta_externa: str = None) -> np.ndarray:
    """Genera o carga en escala de grises uint8 (size x size) los objetivos del plan experimental."""
    rng = np.random.default_rng(seed)
    img = np.zeros((size, size), dtype=np.uint8)

    if nombre == "tablero_ajedrez":
        indices = np.indices((size, size)).sum(axis=0)
        img = np.where(indices % 2 == 0, 255, 0).astype(np.uint8)

    elif nombre == "mitad_vertical":
        img[:, :size // 2] = 0
        img[:, size // 2:] = 255

    elif nombre == "diagonal":
        y, x = np.indices((size, size))
        img = np.where(x >= y, 255, 0).astype(np.uint8)

    elif nombre == "circulo":
        y, x = np.indices((size, size))
        centro = (size - 1) / 2.0
        radio = size * 0.35
        img = np.where((x - centro)**2 + (y - centro)**2 <= radio**2, 255, 0).astype(np.uint8)

    elif nombre == "cruz":
        c = size // 2
        grosor = max(1, size // 8)
        img[c - grosor:c + grosor, :] = 255
        img[:, c - grosor:c + grosor] = 255

    elif nombre == "gradiente":
        fila = np.linspace(0, 255, size, dtype=np.uint8)
        img = np.tile(fila, (size, 1))

    elif nombre == "ruido_uniforme":
        img = rng.integers(0, 256, size=(size, size), dtype=np.uint8)

    elif nombre == "retrato_control":
        # Usa astronauta de skimage en escala de grises como retrato reproducible estándar
        astro_gray = data.astronaut()
        astro_gray = (0.299 * astro_gray[:, :, 0] + 0.587 * astro_gray[:, :, 1] + 0.114 * astro_gray[:, :, 2]).astype(np.uint8)
        resized = transform.resize(astro_gray, (size, size), anti_aliasing=True, preserve_range=True)
        img = np.clip(resized, 0, 255).astype(np.uint8)

    elif nombre == "externa" and ruta_externa:
        pil_img = Image.open(ruta_externa).convert("L").resize((size, size), Image.Resampling.LANCZOS)
        img = np.array(pil_img, dtype=np.uint8)

    else:
        raise ValueError(f"Objetivo no reconocido o ruta faltante: {nombre}")

    return img

def generar_base(tipo: str, size: int = 16, seed: int = 42, target_ref: np.ndarray = None) -> np.ndarray:
    """Construye el vector 1D de intensidades conservadas (multiconjunto inicial)."""
    rng = np.random.default_rng(seed)
    n = size * size

    if tipo == "uniforme_256":
        # Equivalente controlado a np.random.permutation(n).astype(np.uint8)
        base = np.arange(n, dtype=np.uint32) % 256
        base = base.astype(np.uint8)
        rng.shuffle(base)

    elif tipo == "binaria_equilibrada":
        mitad = n // 2
        base = np.array([0] * mitad + [255] * (n - mitad), dtype=np.uint8)
        rng.shuffle(base)

    elif tipo == "histograma_objetivo":
        if target_ref is None:
            raise ValueError("Se requiere target_ref para generar base con histograma idéntico al objetivo.")
        base = target_ref.flatten().copy()
        rng.shuffle(base)

    else:
        raise ValueError(f"Tipo de base no reconocido: {tipo}")

    return base
