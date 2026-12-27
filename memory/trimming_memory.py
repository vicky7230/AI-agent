from memory.memory import Memory


class TrimmingMemory(Memory):
    """Memory that keeps only last 2 user/assistant turns"""

    def add(
        self,
        role: str,
        content: str,
        **kwargs,
    ) -> None:
        # Add the new message first using parent class (Memory)
        super().add(role, content, **kwargs)

        # Then, keep system message plus the most recent 2 turns
        system = [
            message for message in self.messages if message["role"] == "system"
        ]
        turns = [
            message for message in self.messages if message["role"] != "system"
        ]

        self.messages = system + turns[-4:]
