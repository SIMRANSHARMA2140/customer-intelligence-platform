import anyio

from mcp import Client

from src.mcp_server.server import mcp


async def main():

    async with Client(mcp) as client:

        print("\n" + "=" * 70)
        print("MCP SERVER")
        print("=" * 70)

        print(
            "Server:",
            client.server_info.name
        )

        print(
            "Protocol:",
            client.protocol_version
        )


        print("\n" + "=" * 70)
        print("AVAILABLE MCP TOOLS")
        print("=" * 70)

        tools = await client.list_tools()

        for tool in tools.tools:

            print(
                f"- {tool.name}"
            )


        print("\n" + "=" * 70)
        print("TEST: CUSTOMER FEEDBACK SEARCH")
        print("=" * 70)

        result = await client.call_tool(
            "search_customer_feedback",
            {
                "query":
                    "battery drains quickly",

                "top_k":
                    3,
            },
        )

        print(result)


        print("\n" + "=" * 70)
        print("TEST: TREND ANALYSIS")
        print("=" * 70)

        result = await client.call_tool(
            "analyze_customer_trends",
            {
                "topic":
                    "Battery & Charging"
            },
        )

        print(result)

        print("\n" + "=" * 70)
        print("TEST: PRODUCT RECOMMENDATION")
        print("=" * 70)
        result = await client.call_tool(
            "generate_product_recommendation",
            {"topic": "Connectivity"
             },
             )
        print(result)


if __name__ == "__main__":

    anyio.run(main)