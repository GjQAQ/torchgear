from importlib.metadata import version

__version__ = version('torchgear')
del version

from .math import *
from .module import *
from .tensor import *

from . import interpolate
