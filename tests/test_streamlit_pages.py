from pathlib import Path

from streamlit.testing.v1 import AppTest

from pages import _shared
from src import config
from src import inference


def test_information_and_results_pages_render_without_local_artifacts(
    tmp_path: Path, monkeypatch
) -> None:
    empty_models = {
        name: tmp_path / "models" / name
        for name in ("combined", "printed", "handwritten")
    }
    monkeypatch.setattr(_shared, "MODEL_DIRS", empty_models)
    monkeypatch.setattr(inference, "MODEL_DIRS", empty_models)
    monkeypatch.setattr(config, "ARTIFACTS_DIR", tmp_path / "artifacts")

    app = AppTest.from_file(str(config.PROJECT_ROOT / "app.py")).run()
    for page in (
        "pages/1_subir_archivo.py",
        "pages/2_ejemplos_dataset.py",
        "pages/3_metodologia.py",
        "pages/4_diagrama_uml.py",
        "pages/5_resultados.py",
        "pages/6_conclusiones.py",
    ):
        app.switch_page(page).run()
        assert not app.exception, (page, [error.message for error in app.exception])

    app.switch_page("pages/1_subir_archivo.py").run()
    assert any("No hay modelos" in warning.value for warning in app.warning)
    app.switch_page("pages/5_resultados.py").run()
    assert any("No se encuentran métricas" in warning.value for warning in app.warning)
