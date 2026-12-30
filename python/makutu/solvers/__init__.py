"""Solvers classes"""

from .Solver import Solver
from .AcousticSolver import AcousticSolver
from .ElasticSolver import ElasticSolver
from .WaveSolver import WaveSolver
from .LocalTimeStepSolver import LocalTimeStepSolver, suggestLocalTimeStep
from .BoundaryComm import BoundaryComm
from .SharedNodeComm import SharedNodeComm
