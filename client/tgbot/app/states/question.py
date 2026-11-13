"""
FSM conversation states for the bot.
"""

from aiogram.fsm.state import State, StatesGroup


class QuestionFlow(StatesGroup):
    """Multi-step question flow: waiting for user to type their question."""
    waiting_for_question = State()
