import tiktoken



class TikTokenCounter:
    """使用TikToken进行Token计数"""

    def count_tokens(self, text: str, model: str = "gpt-3.5-turbo") -> int:
        """
        使用tiktoken精确计算文本的token数量

        Args:
            text: 需要计算token的文本
            model: 模型名称，默认为gpt-3.5-turbo

        Returns:
            int: token数量
        """
        try:
            encoding = tiktoken.encoding_for_model(model)
            tokens = encoding.encode(text)
            return len(tokens)
        except (KeyError, ValueError) as e:
            print(f"Token计算发生错误: {e}")
            # 如果tiktoken出错，使用备用估算方法
            return int(len(text.split()) * 1.3)  # 简单估算：单词数 * 1.3