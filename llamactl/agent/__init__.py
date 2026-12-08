"""llamactl-agent: an assistant confined to llamactl, driven through typed tools.

`tools` holds the registry and the risk levels, `loop` the model conversation, `web` the
GitHub / PyPI / Hugging Face / web-search clients, `toolbox` the concrete tools, `session`
the saved conversations. Everything below the TUI view takes its model, HTTP and clock as
callables so tests never touch a server or the network.
"""
