Installation
============

Use Linux with Python 3.11 through 3.13 and Git. Create a virtual
environment in the checkout and activate it before installing Haymaker.

.. code-block:: bash

   git clone https://github.com/t1user/haymaker.git
   cd haymaker
   python -m venv venv
   source venv/bin/activate
   python -m pip install .

Optional dependencies
---------------------

Run the command for the extras you need in the same environment.

* ``python -m pip install '.[notebook]'`` installs ``ipykernel`` and research
  packages. Install a Jupyter frontend separately if you need one.
* ``python -m pip install '.[dev]'`` installs the development tools,
  including pytest, Black, mypy and the documentation dependencies.
* ``python -m pip install '.[all]'`` installs all optional dependencies.
