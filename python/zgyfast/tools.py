"""Same as ``pyzgy.tools``."""


def cube(filename):
    from . import SeismicReader

    with SeismicReader(filename) as reader:
        return reader.read_volume()


def dt(reader):
    return 1000 * (reader.samples[1] - reader.samples[0])
