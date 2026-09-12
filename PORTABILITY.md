# Portability notes

Some historical PowerShell helpers retain the original Windows paths or local proxy settings used during the experiments. Before running them on another machine, replace those defaults with repository-relative paths or command-line parameters. The Python training and evaluation entry points are the preferred portable interface.

The package contains no project secrets or private keys. Strings such as `api_key` in third-party example code are variable names, not credentials.
