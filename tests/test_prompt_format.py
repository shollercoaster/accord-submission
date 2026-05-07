"""Tests for prompt_format module."""


from nl2sql.prompt_format import (
    ChatFormat,
    InstructFormat,
    XiYanSQLFormat,
    OmniSQLFormat,
    CHAT_FORMAT,
    INSTRUCT_FORMAT,
    XIYAN_SQL_FORMAT,
    OMNI_SQL_FORMAT,
)


class TestChatFormat:
    """Tests for ChatFormat."""
    
    def test_format_prompt_user_only(self):
        """Should return user prompt when no system."""
        fmt = ChatFormat()
        result = fmt.format_prompt(None, "What is 2+2?")
        assert result == "What is 2+2?"
    
    def test_format_prompt_with_system(self):
        """Should combine system and user."""
        fmt = ChatFormat()
        result = fmt.format_prompt("Be helpful", "What is 2+2?")
        assert "Be helpful" in result
        assert "What is 2+2?" in result
    
    def test_parse_response(self):
        """Should strip whitespace."""
        fmt = ChatFormat()
        assert fmt.parse_response("  hello  ") == "hello"
    
    def test_supports_json_mode(self):
        """Chat format supports JSON."""
        assert ChatFormat().supports_json_mode() is True


class TestInstructFormat:
    """Tests for InstructFormat."""
    
    def test_format_prompt_default_tags(self):
        """Should use default instruction/response tags."""
        fmt = InstructFormat()
        result = fmt.format_prompt(None, "Generate SQL")
        assert "### Instruction" in result
        assert "Generate SQL" in result
        assert "### Response" in result
    
    def test_format_prompt_with_system(self):
        """Should include system before instruction."""
        fmt = InstructFormat()
        result = fmt.format_prompt("You are a SQL expert", "Generate SQL")
        # System should come first
        assert "You are a SQL expert" in result
        system_pos = result.find("You are a SQL expert")
        instruction_pos = result.find("### Instruction")
        assert system_pos < instruction_pos
    
    def test_format_prompt_custom_tags(self):
        """Should use custom tags."""
        fmt = InstructFormat(instruction_tag="[INST]", response_tag="[/INST]")
        result = fmt.format_prompt(None, "Query")
        assert "[INST]" in result
        assert "[/INST]" in result
    
    def test_parse_response_with_tag(self):
        """Should extract content after response tag."""
        fmt = InstructFormat()
        raw = "### Response\nSELECT * FROM users"
        assert fmt.parse_response(raw) == "SELECT * FROM users"
    
    def test_parse_response_without_tag(self):
        """Should return stripped content if no tag."""
        fmt = InstructFormat()
        raw = "  SELECT 1  "
        assert fmt.parse_response(raw) == "SELECT 1"
    
    def test_no_json_mode(self):
        """Instruct format doesn't support JSON."""
        assert InstructFormat().supports_json_mode() is False


class TestXiYanSQLFormat:
    """Tests for XiYanSQLFormat."""
    
    def test_parse_sql_block(self):
        """Should extract SQL from ```sql blocks."""
        fmt = XiYanSQLFormat()
        raw = "### Response\n```sql\nSELECT id FROM users\n```"
        assert fmt.parse_response(raw) == "SELECT id FROM users"
    
    def test_parse_plain_block(self):
        """Should extract from ``` blocks."""
        fmt = XiYanSQLFormat()
        raw = "```\nSELECT 1\n```"
        assert fmt.parse_response(raw) == "SELECT 1"
    
    def test_parse_no_block(self):
        """Should handle raw SQL."""
        fmt = XiYanSQLFormat()
        raw = "SELECT * FROM orders"
        assert fmt.parse_response(raw) == "SELECT * FROM orders"
    
    def test_no_json_mode(self):
        """XiYanSQL doesn't support JSON."""
        assert XiYanSQLFormat().supports_json_mode() is False


class TestOmniSQLFormat:
    """Tests for OmniSQLFormat."""
    
    def test_parse_with_explanation(self):
        """Should remove explanation after SQL."""
        fmt = OmniSQLFormat()
        raw = "SELECT id FROM users\n\nExplanation: This query..."
        assert fmt.parse_response(raw) == "SELECT id FROM users"
    
    def test_parse_with_comment_explanation(self):
        """Should stop at explanation comment."""
        fmt = OmniSQLFormat()
        raw = "SELECT id FROM users\n-- Explanation: gets user IDs"
        assert fmt.parse_response(raw) == "SELECT id FROM users"
    
    def test_parse_sql_block(self):
        """Should extract from code blocks."""
        fmt = OmniSQLFormat()
        raw = "```sql\nSELECT 1\n```"
        assert fmt.parse_response(raw) == "SELECT 1"


class TestDefaultInstances:
    """Tests for module-level format instances."""
    
    def test_chat_format_instance(self):
        assert isinstance(CHAT_FORMAT, ChatFormat)
    
    def test_instruct_format_instance(self):
        assert isinstance(INSTRUCT_FORMAT, InstructFormat)
    
    def test_xiyan_format_instance(self):
        assert isinstance(XIYAN_SQL_FORMAT, XiYanSQLFormat)
    
    def test_omni_format_instance(self):
        assert isinstance(OMNI_SQL_FORMAT, OmniSQLFormat)
