//! Bounded TMLv0 rendering and parsing, checked against official Inkling2 goldens.
//! Ordinary bytes and structural IDs remain separate. Tool outputs are untrusted.
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::fmt;

pub const USER: u32 = 200000;
pub const MODEL: u32 = 200001;
pub const SYSTEM: u32 = 200002;
pub const TOOL: u32 = 200003;
pub const TEXT: u32 = 200004;
pub const IMAGE: u32 = 200005;
pub const END_SAMPLING: u32 = 200006;
pub const THINKING: u32 = 200008;
pub const END_MESSAGE: u32 = 200010;
pub const TOOL_ERROR: u32 = 200022;
pub const XML: u32 = 200024;
pub const INVOKE_JSON: u32 = 200049;
pub const IMAGE_PLACEHOLDER: u32 = 200054;
pub const INVOKE_TEXT: u32 = 200057;
pub const DEFAULT_EFFORT: f64 = 0.9;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ProtocolError {
    InvalidLimits,
    InvalidEffort,
    InvalidMessage(&'static str),
    Limit(&'static str),
    InvalidToken,
    InvalidUtf8,
    InvalidJson,
    InvalidToolCall,
    Incomplete,
    Failed,
}
impl fmt::Display for ProtocolError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidLimits => f.write_str("invalid TMLv0 bounds"),
            Self::InvalidEffort => f.write_str("Inkling effort must be finite and in [0, 1)"),
            Self::InvalidMessage(s) => write!(f, "invalid Inkling message: {s}"),
            Self::Limit(s) => write!(f, "Inkling {s} limit exceeded"),
            Self::InvalidToken => f.write_str("unexpected Inkling control token"),
            Self::InvalidUtf8 => f.write_str("invalid Inkling UTF-8"),
            Self::InvalidJson => f.write_str("invalid or ambiguous Inkling JSON"),
            Self::InvalidToolCall => f.write_str("invalid Inkling tool invocation"),
            Self::Incomplete => f.write_str("generation ended before ModelEndSampling"),
            Self::Failed => f.write_str("Inkling parser has failed or completed"),
        }
    }
}
impl std::error::Error for ProtocolError {}
pub type Result<T> = std::result::Result<T, ProtocolError>;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    System,
    User,
    Assistant,
    Tool,
}
#[derive(Clone, Debug, PartialEq)]
pub enum Content {
    Text(String),
    Thinking(String),
    ToolError(String),
    ToolCall {
        name: String,
        arguments: Map<String, Value>,
    },
    Image {
        index: usize,
        width: usize,
        height: usize,
    },
}
#[derive(Clone, Debug, PartialEq)]
pub struct Message {
    pub role: Role,
    pub name: Option<String>,
    pub content: Vec<Content>,
    pub end_turn: bool,
}
impl Message {
    pub fn text(role: Role, text: impl Into<String>) -> Self {
        Self {
            role,
            name: None,
            content: vec![Content::Text(text.into())],
            end_turn: role == Role::Assistant,
        }
    }
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ToolSpec {
    pub name: String,
    pub description: String,
    pub parameters: Value,
}
#[derive(Clone, Copy, Debug)]
pub struct RenderOptions {
    pub effort: f64,
    pub max_messages: usize,
    pub max_bytes: usize,
    pub max_tokens: usize,
    pub max_images: usize,
}
impl Default for RenderOptions {
    fn default() -> Self {
        Self {
            effort: DEFAULT_EFFORT,
            max_messages: 256,
            max_bytes: 2 * 1024 * 1024,
            max_tokens: 32768,
            max_images: 16,
        }
    }
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Span {
    Special(u32),
    Text(String),
    Image {
        index: usize,
        width: usize,
        height: usize,
        num_tokens: usize,
    },
}
fn validate_name(name: &str) -> Result<()> {
    if name.is_empty() || name.len() > 1024 || name.chars().any(|c| c.is_control()) {
        return Err(ProtocolError::InvalidToolCall);
    }
    Ok(())
}

/// Render whole conversations. No assistant prefill exists in this interface.
pub fn render(
    messages: &[Message],
    tools: &[ToolSpec],
    options: RenderOptions,
) -> Result<Vec<Span>> {
    if options.max_messages == 0 || options.max_bytes == 0 || options.max_tokens == 0 {
        return Err(ProtocolError::InvalidLimits);
    }
    if !options.effort.is_finite() || !(0.0..1.0).contains(&options.effort) {
        return Err(ProtocolError::InvalidEffort);
    }
    if messages.len() > options.max_messages {
        return Err(ProtocolError::Limit("message count"));
    }
    if tools.len() > options.max_messages {
        return Err(ProtocolError::Limit("tool declaration count"));
    }
    let mut parts = 0usize;
    let mut source_bytes = 0usize;
    for m in messages {
        parts = parts
            .checked_add(m.content.len())
            .ok_or(ProtocolError::Limit("content count"))?;
        for part in &m.content {
            let n = match part {
                Content::Text(s) | Content::Thinking(s) | Content::ToolError(s) => s.len(),
                _ => 0,
            };
            source_bytes = source_bytes
                .checked_add(n)
                .ok_or(ProtocolError::Limit("input bytes"))?;
        }
    }
    if parts > options.max_tokens {
        return Err(ProtocolError::Limit("content count"));
    }
    if source_bytes > options.max_bytes {
        return Err(ProtocolError::Limit("input bytes"));
    }
    let mut out = Vec::new();
    let mut bytes = 0usize;
    let mut images = 0usize;
    let text = |out: &mut Vec<Span>, bytes: &mut usize, s: String| -> Result<()> {
        *bytes = bytes
            .checked_add(s.len())
            .ok_or(ProtocolError::Limit("render bytes"))?;
        if *bytes > options.max_bytes {
            return Err(ProtocolError::Limit("render bytes"));
        }
        if !s.is_empty() {
            out.push(Span::Text(s));
        }
        Ok(())
    };
    if !tools.is_empty() {
        #[derive(Serialize)]
        struct Declaration<'a> {
            description: &'a str,
            name: &'a str,
            parameters: &'a Value,
            r#type: &'a str,
        }
        let mut values = Vec::new();
        for t in tools {
            validate_name(&t.name)?;
            if !t.parameters.is_object() {
                return Err(ProtocolError::InvalidToolCall);
            }
            values.push(Declaration {
                description: &t.description,
                name: &t.name,
                parameters: &t.parameters,
                r#type: "function",
            });
        }
        out.push(Span::Special(SYSTEM));
        text(&mut out, &mut bytes, "tool_declare".into())?;
        out.push(Span::Special(XML));
        let declaration = bounded_json(&values, options.max_bytes.saturating_sub(bytes))?;
        text(&mut out, &mut bytes, declaration)?;
        out.push(Span::Special(END_MESSAGE));
    }
    let emit_effort = |out: &mut Vec<Span>, bytes: &mut usize| -> Result<()> {
        out.extend([Span::Special(SYSTEM), Span::Special(TEXT)]);
        // Inkling2 0.5.0 quantizes its directive to hundredths with ties-to-even
        // (verified at .005, .015, .125, .135, .995), then omits trailing zeroes.
        let rounded_effort = (options.effort * 100.0).round_ties_even() / 100.0;
        let number = if rounded_effort == 0.0 {
            "0".into()
        } else {
            rounded_effort.to_string()
        };
        text(out, bytes, format!("Thinking effort level: {number}"))?;
        out.push(Span::Special(END_MESSAGE));
        Ok(())
    };
    let mut effort_emitted = false;
    for m in messages {
        if m.role != Role::System && !effort_emitted {
            emit_effort(&mut out, &mut bytes)?;
            effort_emitted = true;
        }
        if let Some(n) = &m.name {
            validate_name(n)?;
        }
        if m.end_turn && m.role != Role::Assistant {
            return Err(ProtocolError::InvalidMessage(
                "only assistant ends a model turn",
            ));
        }
        for part in &m.content {
            out.push(Span::Special(match m.role {
                Role::System => SYSTEM,
                Role::User => USER,
                Role::Assistant => MODEL,
                Role::Tool => TOOL,
            }));
            let name = match part {
                Content::ToolCall { name, .. } => {
                    if m.role != Role::Assistant {
                        return Err(ProtocolError::InvalidToolCall);
                    }
                    validate_name(name)?;
                    if m.name.as_ref().is_some_and(|n| n != name) {
                        return Err(ProtocolError::InvalidToolCall);
                    }
                    Some(name)
                }
                _ => m.name.as_ref(),
            };
            if let Some(n) = name {
                text(&mut out, &mut bytes, n.clone())?;
            }
            match part {
                Content::Text(s) => {
                    out.push(Span::Special(TEXT));
                    text(&mut out, &mut bytes, s.clone())?;
                }
                Content::Thinking(s) => {
                    if m.role != Role::Assistant {
                        return Err(ProtocolError::InvalidMessage("thinking requires assistant"));
                    }
                    out.push(Span::Special(THINKING));
                    text(&mut out, &mut bytes, s.clone())?;
                }
                Content::ToolError(s) => {
                    if m.role != Role::Tool {
                        return Err(ProtocolError::InvalidMessage(
                            "tool errors require tool author",
                        ));
                    }
                    out.push(Span::Special(TOOL_ERROR));
                    text(&mut out, &mut bytes, s.clone())?;
                }
                Content::ToolCall { name, arguments } => {
                    out.push(Span::Special(INVOKE_JSON));
                    let n = serde_json::to_string(name).map_err(|_| ProtocolError::InvalidJson)?;
                    let a = bounded_json(arguments, options.max_bytes.saturating_sub(bytes))?;
                    text(
                        &mut out,
                        &mut bytes,
                        format!("{{\"name\":{n},\"args\":{a}}}"),
                    )?;
                }
                Content::Image {
                    index,
                    width,
                    height,
                } => {
                    if !matches!(m.role, Role::User | Role::Tool) || *width == 0 || *height == 0 {
                        return Err(ProtocolError::InvalidMessage("image author/dimensions"));
                    }
                    images += 1;
                    if images > options.max_images {
                        return Err(ProtocolError::Limit("image count"));
                    }
                    let count = width
                        .checked_add(39)
                        .and_then(|w| {
                            height
                                .checked_add(39)
                                .and_then(|h| (w / 40).checked_mul(h / 40))
                        })
                        .ok_or(ProtocolError::Limit("image tokens"))?;
                    if count > options.max_tokens {
                        return Err(ProtocolError::Limit("image tokens"));
                    }
                    out.push(Span::Special(IMAGE));
                    out.push(Span::Image {
                        index: *index,
                        width: *width,
                        height: *height,
                        num_tokens: count,
                    });
                }
            }
            out.push(Span::Special(END_MESSAGE));
        }
        if m.end_turn {
            out.push(Span::Special(END_SAMPLING));
        }
    }
    if !effort_emitted {
        emit_effort(&mut out, &mut bytes)?;
    }
    if out.len()
        > options
            .max_tokens
            .checked_mul(3)
            .ok_or(ProtocolError::Limit("render spans"))?
    {
        return Err(ProtocolError::Limit("render spans"));
    }
    Ok(out)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImagePlacement {
    pub start: usize,
    pub len: usize,
    pub index: usize,
    pub width: usize,
    pub height: usize,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EncodedPrompt {
    pub tokens: Vec<u32>,
    pub images: Vec<ImagePlacement>,
}
/// The injected H200k encoder MUST encode ordinary bytes, not recognize specials.
pub fn encode_spans(
    spans: &[Span],
    max_tokens: usize,
    mut ordinary: impl FnMut(&str) -> Result<Vec<u32>>,
) -> Result<EncodedPrompt> {
    let mut out = EncodedPrompt {
        tokens: Vec::new(),
        images: Vec::new(),
    };
    for span in spans {
        match span {
            Span::Special(t) => out.tokens.push(*t),
            Span::Text(s) => {
                let ids = ordinary(s)?;
                if ids.iter().any(|&id| id >= 199999) {
                    return Err(ProtocolError::InvalidToken);
                }
                out.tokens.extend(ids);
            }
            Span::Image {
                index,
                width,
                height,
                num_tokens,
            } => {
                let end = out
                    .tokens
                    .len()
                    .checked_add(*num_tokens)
                    .ok_or(ProtocolError::Limit("prompt tokens"))?;
                if end > max_tokens {
                    return Err(ProtocolError::Limit("prompt tokens"));
                }
                out.images.push(ImagePlacement {
                    start: out.tokens.len(),
                    len: *num_tokens,
                    index: *index,
                    width: *width,
                    height: *height,
                });
                out.tokens.resize(end, IMAGE_PLACEHOLDER);
            }
        }
        if out.tokens.len() > max_tokens {
            return Err(ProtocolError::Limit("prompt tokens"));
        }
    }
    Ok(out)
}

#[derive(Clone, Copy, Debug)]
pub struct ParserLimits {
    pub max_output_bytes: usize,
    pub max_message_bytes: usize,
    pub max_calls: usize,
    pub max_messages: usize,
    pub max_json_depth: usize,
}
impl Default for ParserLimits {
    fn default() -> Self {
        Self {
            max_output_bytes: 1024 * 1024,
            max_message_bytes: 64 * 1024,
            max_calls: 32,
            max_messages: 256,
            max_json_depth: 64,
        }
    }
}
#[derive(Clone, Debug, PartialEq)]
pub struct ParsedToolCall {
    pub name: String,
    pub arguments: Map<String, Value>,
}
#[derive(Clone, Debug, PartialEq)]
pub enum ParsedContent {
    Text(String),
    Thinking(String),
    ToolError(String),
    ToolCall(ParsedToolCall),
    ToolText(String),
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Event {
    TextDelta(String),
    ThinkingDelta(String),
    ToolErrorDelta(String),
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum State {
    Between,
    Header,
    Text,
    Thinking,
    ToolError,
    Json,
    ToolText,
    Complete,
    Failed,
}
/// Tool calls stay private until finish succeeds after the actual stop ID.
pub struct Parser {
    limits: ParserLimits,
    state: State,
    total: usize,
    header: Vec<u8>,
    body: Vec<u8>,
    emitted: usize,
    complete_messages: Vec<ParsedContent>,
    calls: usize,
}
impl Parser {
    pub fn new(limits: ParserLimits) -> Result<Self> {
        if limits.max_output_bytes == 0
            || limits.max_message_bytes == 0
            || limits.max_message_bytes > limits.max_output_bytes
            || limits.max_calls == 0
            || limits.max_messages == 0
            || limits.max_json_depth == 0
            || limits.max_json_depth > 128
        {
            return Err(ProtocolError::InvalidLimits);
        }
        Ok(Self {
            limits,
            state: State::Between,
            total: 0,
            header: Vec::new(),
            body: Vec::new(),
            emitted: 0,
            complete_messages: Vec::new(),
            calls: 0,
        })
    }
    pub fn is_complete(&self) -> bool {
        self.state == State::Complete
    }
    pub fn push(&mut self, token: u32, ordinary_bytes: &[u8]) -> Result<Vec<Event>> {
        if matches!(self.state, State::Complete | State::Failed) {
            self.state = State::Failed;
            self.complete_messages.clear();
            return Err(ProtocolError::Failed);
        }
        let result = self.push_inner(token, ordinary_bytes);
        if result.is_err() {
            self.state = State::Failed;
            self.complete_messages.clear();
            self.body.clear();
            self.header.clear();
        }
        result
    }
    fn push_inner(&mut self, token: u32, bytes: &[u8]) -> Result<Vec<Event>> {
        self.total = self
            .total
            .checked_add(bytes.len().max(1))
            .ok_or(ProtocolError::Limit("output bytes"))?;
        if self.total > self.limits.max_output_bytes {
            return Err(ProtocolError::Limit("output bytes"));
        }
        if token < 199999 {
            if bytes.is_empty() {
                return Err(ProtocolError::InvalidToken);
            }
            let dest = if self.state == State::Header {
                &mut self.header
            } else if matches!(
                self.state,
                State::Text | State::Thinking | State::ToolError | State::Json | State::ToolText
            ) {
                &mut self.body
            } else {
                return Err(ProtocolError::InvalidToken);
            };
            if dest
                .len()
                .checked_add(bytes.len())
                .ok_or(ProtocolError::Limit("message bytes"))?
                > self.limits.max_message_bytes
            {
                return Err(ProtocolError::Limit("message bytes"));
            }
            dest.extend_from_slice(bytes);
            if self.state == State::Header && self.header.len() > 1024 {
                return Err(ProtocolError::Limit("author name"));
            }
            return self.delta();
        }
        if !bytes.is_empty() {
            return Err(ProtocolError::InvalidToken);
        }
        if self.state == State::Header && !self.header.is_empty() {
            validate_name(
                std::str::from_utf8(&self.header).map_err(|_| ProtocolError::InvalidUtf8)?,
            )?;
        }
        match (self.state, token) {
            (State::Between, MODEL) => {
                self.state = State::Header;
                self.header.clear();
            }
            (State::Between, END_SAMPLING) => self.state = State::Complete,
            (State::Header, TEXT) => self.state = State::Text,
            (State::Header, THINKING) => self.state = State::Thinking,
            (State::Header, TOOL_ERROR) => self.state = State::ToolError,
            (State::Header, INVOKE_JSON) => self.state = State::Json,
            (State::Header, INVOKE_TEXT) => self.state = State::ToolText,
            (
                State::Text | State::Thinking | State::ToolError | State::Json | State::ToolText,
                END_MESSAGE,
            ) => {
                if self.complete_messages.len() == self.limits.max_messages {
                    return Err(ProtocolError::Limit("output messages"));
                }
                let text = std::str::from_utf8(&self.body)
                    .map_err(|_| ProtocolError::InvalidUtf8)?
                    .to_owned();
                let part = match self.state {
                    State::Text => ParsedContent::Text(text),
                    State::Thinking => ParsedContent::Thinking(text),
                    State::ToolError => ParsedContent::ToolError(text),
                    State::ToolText => ParsedContent::ToolText(text),
                    State::Json => {
                        if self.calls == self.limits.max_calls {
                            return Err(ProtocolError::Limit("tool calls"));
                        }
                        let call = parse_call(&text, &self.header, self.limits.max_json_depth)?;
                        self.calls += 1;
                        ParsedContent::ToolCall(call)
                    }
                    _ => unreachable!(),
                };
                self.complete_messages.push(part);
                self.body.clear();
                self.emitted = 0;
                self.state = State::Between;
            }
            _ => return Err(ProtocolError::InvalidToken),
        }
        Ok(Vec::new())
    }
    fn delta(&mut self) -> Result<Vec<Event>> {
        if !matches!(self.state, State::Text | State::Thinking | State::ToolError) {
            return Ok(Vec::new());
        }
        let bytes = &self.body[self.emitted..];
        let n = match std::str::from_utf8(bytes) {
            Ok(s) => s.len(),
            Err(e) if e.error_len().is_none() => e.valid_up_to(),
            Err(_) => return Err(ProtocolError::InvalidUtf8),
        };
        if n == 0 {
            return Ok(Vec::new());
        }
        let text = std::str::from_utf8(&bytes[..n])
            .map_err(|_| ProtocolError::InvalidUtf8)?
            .to_owned();
        self.emitted += n;
        Ok(vec![match self.state {
            State::Thinking => Event::ThinkingDelta(text),
            State::ToolError => Event::ToolErrorDelta(text),
            _ => Event::TextDelta(text),
        }])
    }
    pub fn finish(self) -> Result<Vec<ParsedContent>> {
        match self.state {
            State::Complete => Ok(self.complete_messages),
            State::Failed => Err(ProtocolError::Failed),
            _ => Err(ProtocolError::Incomplete),
        }
    }
}

fn bounded_json(value: &impl Serialize, max: usize) -> Result<String> {
    struct Writer {
        bytes: Vec<u8>,
        max: usize,
    }
    impl std::io::Write for Writer {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            if bytes.len() > self.max.saturating_sub(self.bytes.len()) {
                return Err(std::io::Error::other("JSON byte limit"));
            }
            self.bytes.extend_from_slice(bytes);
            Ok(bytes.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    let mut out = Writer {
        bytes: Vec::new(),
        max,
    };
    serde_json::to_writer(&mut out, value).map_err(|_| ProtocolError::Limit("JSON bytes"))?;
    String::from_utf8(out.bytes).map_err(|_| ProtocolError::InvalidUtf8)
}

fn parse_call(text: &str, header: &[u8], max_depth: usize) -> Result<ParsedToolCall> {
    let (mut depth, mut quoted, mut escaped) = (0usize, false, false);
    for b in text.bytes() {
        if quoted {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                quoted = false;
            }
        } else {
            match b {
                b'"' => quoted = true,
                b'{' | b'[' => {
                    depth += 1;
                    if depth > max_depth {
                        return Err(ProtocolError::Limit("JSON depth"));
                    }
                }
                b'}' | b']' => depth = depth.saturating_sub(1),
                _ => {}
            }
        }
    }
    let UniqueValue(v) =
        serde_json::from_str::<UniqueValue>(text).map_err(|_| ProtocolError::InvalidJson)?;
    let Value::Object(mut object) = v else {
        return Err(ProtocolError::InvalidToolCall);
    };
    if object.len() != 2 {
        return Err(ProtocolError::InvalidToolCall);
    }
    let Some(Value::String(name)) = object.remove("name") else {
        return Err(ProtocolError::InvalidToolCall);
    };
    validate_name(&name)?;
    let Some(Value::Object(arguments)) = object.remove("args") else {
        return Err(ProtocolError::InvalidToolCall);
    };
    let author = std::str::from_utf8(header).map_err(|_| ProtocolError::InvalidUtf8)?;
    if !author.is_empty() && author != name {
        return Err(ProtocolError::InvalidToolCall);
    }
    Ok(ParsedToolCall { name, arguments })
}

struct UniqueValue(Value);
impl<'de> Deserialize<'de> for UniqueValue {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        struct Visitor;
        impl<'de> serde::de::Visitor<'de> for Visitor {
            type Value = UniqueValue;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("JSON with unique object keys")
            }
            fn visit_bool<E: serde::de::Error>(
                self,
                v: bool,
            ) -> std::result::Result<Self::Value, E> {
                Ok(UniqueValue(v.into()))
            }
            fn visit_i64<E: serde::de::Error>(self, v: i64) -> std::result::Result<Self::Value, E> {
                Ok(UniqueValue(v.into()))
            }
            fn visit_u64<E: serde::de::Error>(self, v: u64) -> std::result::Result<Self::Value, E> {
                Ok(UniqueValue(v.into()))
            }
            fn visit_f64<E: serde::de::Error>(self, v: f64) -> std::result::Result<Self::Value, E> {
                serde_json::Number::from_f64(v)
                    .map(|n| UniqueValue(Value::Number(n)))
                    .ok_or_else(|| E::custom("nonfinite number"))
            }
            fn visit_str<E: serde::de::Error>(
                self,
                v: &str,
            ) -> std::result::Result<Self::Value, E> {
                Ok(UniqueValue(v.into()))
            }
            fn visit_string<E: serde::de::Error>(
                self,
                v: String,
            ) -> std::result::Result<Self::Value, E> {
                Ok(UniqueValue(v.into()))
            }
            fn visit_unit<E: serde::de::Error>(self) -> std::result::Result<Self::Value, E> {
                Ok(UniqueValue(Value::Null))
            }
            fn visit_none<E: serde::de::Error>(self) -> std::result::Result<Self::Value, E> {
                Ok(UniqueValue(Value::Null))
            }
            fn visit_seq<A: serde::de::SeqAccess<'de>>(
                self,
                mut a: A,
            ) -> std::result::Result<Self::Value, A::Error> {
                let mut v = Vec::new();
                while let Some(UniqueValue(x)) = a.next_element()? {
                    v.push(x);
                }
                Ok(UniqueValue(Value::Array(v)))
            }
            fn visit_map<A: serde::de::MapAccess<'de>>(
                self,
                mut a: A,
            ) -> std::result::Result<Self::Value, A::Error> {
                let mut v = Map::new();
                while let Some((k, UniqueValue(x))) = a.next_entry::<String, UniqueValue>()? {
                    if v.insert(k, x).is_some() {
                        return Err(serde::de::Error::custom("duplicate key"));
                    }
                }
                Ok(UniqueValue(Value::Object(v)))
            }
        }
        d.deserialize_any(Visitor)
    }
}
