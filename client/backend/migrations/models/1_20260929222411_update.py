from tortoise import BaseDBAsyncClient

RUN_IN_TRANSACTION = True


async def upgrade(db: BaseDBAsyncClient) -> str:
    return """
        ALTER TABLE "message" ALTER COLUMN "forwarded_from" DROP NOT NULL;
        ALTER TABLE "message" ALTER COLUMN "forwarded_from_id" DROP NOT NULL;"""


async def downgrade(db: BaseDBAsyncClient) -> str:
    return """
        ALTER TABLE "message" ALTER COLUMN "forwarded_from" SET NOT NULL;
        ALTER TABLE "message" ALTER COLUMN "forwarded_from_id" SET NOT NULL;"""


MODELS_STATE = (
    "eJztmlFv2zYQgP+KoKcUyApbs9PCb67rrFkbe0i0regwELRE20Qk0iWpxkbn/z6QkiyJkh"
    "xJ9bJY0Jt9vKOojzze8ajvpk9d5PHXE0oEdIQ5Mr6bBPrIHBl606Vhws0maZACARee0nVS"
    "SgsuWNjXEnocXRqmi7jD8EZgSsyRQQLPk0LqcMEwWSWigOCvAQKCrpBYI2aOjL/+vjRMTF"
    "y0RTz+u3kAS4w8NzNY7MpnKzkQu42S3RBxrRTl0xbAoV7gk0R5sxNrSg7amKjhrxBBDAok"
    "uxcskMOXo4teNH6jcKSJSjjElI2LljDwROp1FyCRmQDM5ja4n9oAmDUAOZRIuJgIrt5+JY"
    "fwk9UfvBm8/flq8PbSMNUwD5I3+/DRCZjQUOGZ2eZetUMBQw3FOIG6xIwLoP7l4E7WkBXT"
    "zVpplLlgOuWYaQpzBPFAOVZJMCdL6zk4+3ALPERWYm2OjGHfOkL1j/Hd5MP47mLYt17JR1"
    "IGndBHZlGTFbZJ9AlqDzYgnTHqQFcCvVlTggAJ/AVidVjrdh3uSrh9xDlcIVBrf84aPb1P"
    "nwHpE+zUMvYtHwo36ghYHvE1ZQivyEe0U6RvCBeQOEX7RRTtb5OezovwPl5EsTQZIoOPh4"
    "xBW1uUABd5SITOP76fjN9PTUV6AZ2HR8hckEEuW6hFNclBN9/kW74ugQSuFB/5InLYGvqC"
    "HCw1K+U5WGoRdDnYWXn2sRzM56sQT41YlbZpFKdyiP/v7TMTqKzhVYVAZQ2vSgOVassGKh"
    "eKAsbvoUAC+6iYc2yjMXYjo9fxjzMkfgSwfXM7vbfHt7/J7n3Ov3qK1NieyhZLSXea9EKf"
    "i0Mnxp839gdD/jW+zGdThZNysWLqiYme/cWUY4KBoIDQRwDdNJNYHItyUwsCgrfxXFT1o5"
    "xhC53palDBl64Gpa4km7KehFwsWdT0pcTqBN70MnOTVjhTOE+N3KnAtH2nqNP7k0Bbkcds"
    "o21JZhXrt4HtMc+ZfrYzThMzvLgdf36VcZxP89kvsXqK+eTT/F0Ba4CIwAIjnof+6/18Vg"
    "49Y6jvYtgRxj+Gh/kZnl6PzIIkcnwWdODaniQ70GdhSZk8TiEXLBn1a9Uec5Zt8IJnqNNk"
    "wRWWa6pSLy7bdOBLCr/4AQGGoCPHVrDllB6g84aNCmWNstPeiz5MpzJ/zBvzLbTtEOuI1w"
    "gy0QhwgWWHV8e7oZ5XJw+J9bv0o3n6wdDG2wFBQaPLixLr7hYjv7gDjlg9uCmLDuiT10L6"
    "Uuzuh56+Hypx3+KLIn0xnwDw71E37aSb8t+6V28J6dTHRlnY7yLD6493yIPqHUo5pz5rag"
    "fqXAgrrGDUQdQ6X9//l9e3ynEL7m5jhy6/uI13ju7W9qwC77FbW4GFV6s2fjDoyibV6lUN"
    "qlQ/WJt62fd4J6OcyyerhOQoWeoCzjMGnDFi2FkXhZyo5WjQgYlOF3baEna+IcYjD6u6K6"
    "ZMWrgrWsNhpU+Fhkc+FRrqsUc6VQ3CkXoL6fZ7vQp0+71eKV3VlqUrT3eIFJzuyoueKZMf"
    "qnu+NNrPUfisEe5PH8z2/wLRDtEi"
)
