#!/bin/bash

python -c "import torch; print(\"Cuda available: \", torch.cuda.is_available())"
