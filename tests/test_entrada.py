from pathlib import Path

import pytest

from agente_cv.entrada import MAX_BYTES, ArchivoInvalido, leer_cv
from agente_cv.main import main


def test_acepta_txt_utf8_con_bom_y_extension_en_mayusculas(tmp_path: Path) -> None:
    ruta = tmp_path / "CV.TXT"
    ruta.write_text("Formación", encoding="utf-8-sig")
    assert leer_cv(ruta) == "Formación"


@pytest.mark.parametrize(
    ("nombre", "contenido", "motivo"),
    [
        ("cv.pdf", b"texto", "no es un archivo .txt"),
        ("cv", b"texto", "no es un archivo .txt"),
        ("cv.txt", b"%PDF-1.7 falso", "texto plano"),
        ("cv.txt", b"PK\x03\x04\x00\x00", "texto plano"),
        ("cv.txt", "Formación".encode("cp1252"), "UTF-8"),
        ("cv.txt", b"  \n ", "vacío"),
        ("cv.txt", b"a" * (MAX_BYTES + 1), "supera"),
    ],
)
def test_rechaza_archivos_invalidos(
    tmp_path: Path, nombre: str, contenido: bytes, motivo: str
) -> None:
    ruta = tmp_path / nombre
    ruta.write_bytes(contenido)
    with pytest.raises(ArchivoInvalido, match=motivo):
        leer_cv(ruta)


def test_rechaza_archivo_inexistente_y_carpeta(tmp_path: Path) -> None:
    (tmp_path / "carpeta.txt").mkdir()
    for nombre in ("no_esta.txt", "carpeta.txt"):
        with pytest.raises(ArchivoInvalido, match="No existe"):
            leer_cv(tmp_path / nombre)


def test_cli_termina_con_mensaje_claro(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as salida:
        main(["--cv", "curriculum.docx"])
    assert salida.value.code == 2
    assert "no es un archivo .txt" in capsys.readouterr().err
