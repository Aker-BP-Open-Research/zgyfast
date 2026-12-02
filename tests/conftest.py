# Adapted from tests/conftest.py of pyzgy (https://github.com/equinor/pyzgy, Apache-2.0),
# changed to test zgyfast.
import pytest
import pathlib

D = pathlib.Path(__file__).parent / "data"

TEMP_TEST_DATA_DIR = "pyzgy_test_tmp"

@pytest.fixture(scope="session")
def temp_dir(tmpdir_factory):
    tdir = tmpdir_factory.mktemp(TEMP_TEST_DATA_DIR)
    return pathlib.Path(str(tdir))

@pytest.fixture(params=[
    (str(D / "small-32bit.zgy"), str(D / "small-32bit.sgy")),
    (str(D / "small-16bit.zgy"), str(D / "small-16bit.sgy")),
    (str(D / "small-8bit.zgy"), str(D / "small-8bit.sgy")),
    (str(D / "small-32bit_translated.zgy"), str(D / "small-32bit_translated.sgy")),
    (str(D / "small-32bit_rotated.zgy"), str(D / "small-32bit_rotated.sgy")),
    ],
    ids=["32bit", "16bit", "8bit", "translated", "rotated"],
    scope="session")
def zgy_sgy_file_pairs(request):
    return request.param
