//! Compatibility template identity; production uses the typed protocol renderer.
pub const CHAT_TEMPLATE: &str = concat!(
    "{% set state = namespace(effort=false) %}",
    "{% for message in messages %}",
    "{% if not state.effort and message.role != 'system' %}<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>{% set state.effort = true %}{% endif %}",
    "{% if message.role == 'system' %}<|message_system|>",
    "{% elif message.role == 'user' %}<|message_user|>",
    "{% elif message.role == 'assistant' %}<|message_model|>",
    "{% elif message.role == 'tool' %}<|message_tool|>",
    "{% else %}{{ raise_exception('Unsupported Inkling message role') }}{% endif %}",
    "<|content_text|>{{ message.content }}<|end_message|>",
    "{% if message.role == 'assistant' %}<|content_model_end_sampling|>{% endif %}",
    "{% endfor %}{% if not state.effort %}<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>{% endif %}"
);
