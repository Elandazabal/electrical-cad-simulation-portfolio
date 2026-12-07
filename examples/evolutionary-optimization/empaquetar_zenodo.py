import os
import glob
import zipfile
import markdown
from weasyprint import HTML

# 1. Convertir Markdown a HTML con estilo académico y renderizar PDF
with open("Proyecto_Loteria_de_Informacion_v2.md", "r", encoding="utf-8") as f:
    md_text = f.read()

html_body = markdown.markdown(md_text, extensions=["tables", "fenced_code"])
html_doc = f"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="utf-8">
<style>
  body {{ font-family: 'DejaVu Serif', Georgia, serif; font-size: 10.5pt; line-height: 1.45; margin: 2cm; color: #111; }}
  h1 {{ font-size: 16pt; border-bottom: 1.5px solid #222; padding-bottom: 6px; }}
  h2 {{ font-size: 13pt; margin-top: 18px; color: #1a365d; }}
  h3 {{ font-size: 11pt; margin-top: 14px; }}
  table {{ border-collapse: collapse; width: 100%; margin: 14px 0; font-size: 8.5pt; }}
  th, td {{ border: 1px solid #888; padding: 5px 6px; text-align: left; }}
  th {{ background-color: #f0f4f8; font-weight: bold; }}
  code {{ font-family: 'DejaVu Sans Mono', monospace; background: #f4f4f4; padding: 1px 4px; font-size: 9pt; }}
</style>
</head>
<body>
{html_body}
</body>
</html>"""

pdf_path = "Proyecto_Loteria_de_Informacion_v2.pdf"
HTML(string=html_doc).write_pdf(pdf_path)
print(f"[OK] PDF generado: {pdf_path}")

# 2. Crear archivo ZIP reproducible para Zenodo
zip_path = "Loteria_Informacion_v2_Zenodo.zip"
archivos = [
    "Proyecto_Loteria_de_Informacion_v2.md",
    "Proyecto_Loteria_de_Informacion_v2.pdf",
    "requirements.txt",
    "resultados/tabla_consolidada.csv",
    "resultados/tabla_consolidada.json",
    "resultados/figura_1_retrato_160x160.png",
]
archivos += sorted(glob.glob("src/*.py"))
archivos += sorted(glob.glob("resultados/protocolo_v1/*/comparativa_consolidada.png"))

with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
    for ruta in archivos:
        if os.path.exists(ruta):
            zf.write(ruta)

print(f"[OK] Paquete ZIP generado: {zip_path} ({os.path.getsize(zip_path) / (1024*1024):.2f} MB)")
