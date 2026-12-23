from mcp_seq_alignment.mcp.server import mcp

if __name__ == "__main__":
    mcp.run(transport="streamable-http")
