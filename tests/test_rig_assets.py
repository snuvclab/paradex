from pathlib import Path
from xml.etree import ElementTree


def test_top_level_robot_urdf_meshes_exist():
    models = Path(__file__).resolve().parents[1] / "rsc" / "robot"
    files = list(models.glob("*.urdf"))
    assert files
    for model in files:
        for mesh in ElementTree.parse(model).iter("mesh"):
            path = model.parent / mesh.attrib["filename"]
            assert path.is_file(), (model, path)
