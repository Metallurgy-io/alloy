use super::backend::*;
use super::memory::*;
use crate::{
    error::EngineError,
    parser_allocation::ParserAllocation,
    registry::Registry,
    rendering::{self, PinnedTokenizer, RenderingBinding},
    runtime::TextDecoder,
    types::{ContextSnapshot, ModelProfileId, RenderedContext},
};
use inkling::protocol as tml;
use std::{collections::BTreeMap, sync::Arc};

fn inkling_protocol_error(error: impl std::fmt::Display) -> EngineError {
    execution_error("Inkling TMLv0 protocol", error.to_string())
}

/// Parts returned to multimodal adapters before binding their media payloads.
pub struct InklingRenderParts {
    /// Exact tokens and versioned identity produced by typed TMLv0 rendering.
    pub rendered: RenderedContext,
    /// Placeholder ranges that must receive the matching vision embeddings.
    pub images: Vec<tml::ImagePlacement>,
}

impl MlxBackend {
    pub(super) fn inkling_parser_scratch_bound(&self) -> Result<u64, EngineError> {
        // Separate from the fixed proposal slab: the family parser retains
        // bounded message/body vectors and serde JSON nodes. A 128x allowance
        // covers node/key/Vec capacity growth, simultaneous body/decoded JSON
        // and proposal serialization; native allocator/RSS overhead remains
        // the runtime's separate headroom, as for other family plans.
        sum(&[
            product(as_u64(self.limits.max_rendered_bytes)?, 128)?,
            product(as_u64(self.limits.max_messages)?, 256)?,
            product(as_u64(self.limits.max_token_bytes)?, 4)?,
            1024 * 1024,
        ])
    }
    /// Render the existing text/tool-context API through exact typed TMLv0.
    pub(super) fn render_inkling(
        &self,
        registry: &Registry,
        context: ContextSnapshot,
    ) -> Result<RenderedContext, EngineError> {
        let mut messages = Vec::new();
        let role = |r: &str| -> Result<tml::Role, EngineError> {
            match r {
                "system" => Ok(tml::Role::System),
                "user" => Ok(tml::Role::User),
                "assistant" => Ok(tml::Role::Assistant),
                "tool" => Ok(tml::Role::Tool),
                _ => Err(EngineError::invalid_request(
                    "Inkling role",
                    "unsupported role",
                )),
            }
        };
        for m in context.messages() {
            messages.push(tml::Message::text(
                role(m.role.as_str())?,
                m.content.clone(),
            ));
        }
        let mut tools = Vec::new();
        if let Some(tool_context) = context.tool_context() {
            if !self.tool_call_parsing {
                return Err(EngineError::unsupported(
                    "Inkling tools",
                    "enable admitted tool parser storage",
                ));
            }
            for value in tool_context
                .tool_values()
                .as_array()
                .ok_or_else(|| internal("tool definitions are not an array"))?
            {
                let f = &value["function"];
                tools.push(tml::ToolSpec {
                    name: f["name"]
                        .as_str()
                        .ok_or_else(|| internal("missing tool name"))?
                        .into(),
                    description: f["description"].as_str().unwrap_or_default().into(),
                    parameters: f["parameters"].clone(),
                });
            }
            for value in tool_context.messages() {
                match value["kind"].as_str() {
                    Some("call") => {
                        let name = value["call"]["name"]
                            .as_str()
                            .ok_or_else(|| internal("missing historical tool name"))?
                            .to_owned();
                        let arguments = value["call"]["arguments"]
                            .as_object()
                            .cloned()
                            .ok_or_else(|| {
                                internal("historical tool arguments must be an object")
                            })?;
                        messages.push(tml::Message {
                            role: tml::Role::Assistant,
                            name: None,
                            content: vec![tml::Content::ToolCall { name, arguments }],
                            end_turn: true,
                        });
                    }
                    Some("result") => {
                        let name = value["tool_name"]
                            .as_str()
                            .ok_or_else(|| internal("unlinked Inkling tool result"))?
                            .to_owned();
                        let result = &value["result"];
                        let text = result["content"]
                            .as_str()
                            .ok_or_else(|| internal("missing Inkling tool result text"))?
                            .to_owned();
                        let content = if result["is_error"].as_bool().unwrap_or(false) {
                            tml::Content::ToolError(text)
                        } else {
                            tml::Content::Text(text)
                        };
                        messages.push(tml::Message {
                            role: tml::Role::Tool,
                            name: Some(name),
                            content: vec![content],
                            end_turn: false,
                        });
                    }
                    Some("text") => messages.push(tml::Message::text(
                        role(value["role"].as_str().unwrap_or_default())?,
                        value["content"].as_str().unwrap_or_default(),
                    )),
                    _ => return Err(internal("unknown tool history block")),
                }
            }
        }
        Ok(self
            .render_inkling_messages(
                registry,
                &context,
                &messages,
                &tools,
                tml::DEFAULT_EFFORT,
                &[],
            )?
            .rendered)
    }

    /// Structured callers supply exact thinking/media history and an independently
    /// computed media identity. Images remain placements until the vision loader
    /// binds the actual pixel payloads; a text-only caller must reject them.
    pub fn render_inkling_messages(
        &self,
        registry: &Registry,
        context: &ContextSnapshot,
        messages: &[tml::Message],
        tools: &[tml::ToolSpec],
        effort: f64,
        media_identity: &[u8],
    ) -> Result<InklingRenderParts, EngineError> {
        let resolved = registry.resolve_profile(context.profile_id())?;
        let data = self.data(resolved.artifact())?;
        let ordinary = data
            .ordinary_tokenizer
            .as_ref()
            .ok_or_else(|| internal("Inkling ordinary tokenizer not constructed"))?;
        let spans = tml::render(
            messages,
            tools,
            tml::RenderOptions {
                effort,
                max_messages: self.limits.max_messages,
                max_bytes: self.limits.max_input_bytes,
                max_tokens: resolved.profile().context_limit_tokens(),
                max_images: self.limits.max_messages,
            },
        )
        .map_err(inkling_protocol_error)?;
        let encoded = tml::encode_spans(&spans, resolved.profile().context_limit_tokens(), |s| {
            ordinary
                .encode(s, false)
                .map(|e| e.get_ids().to_vec())
                .map_err(|_| tml::ProtocolError::InvalidToken)
        })
        .map_err(inkling_protocol_error)?;
        let mut text = String::new();
        for span in &spans {
            let part = match span {
                tml::Span::Special(id) => data
                    .tokenizer
                    .tokenizer()
                    .id_to_token(*id)
                    .ok_or_else(|| internal("missing Inkling control spelling"))?,
                tml::Span::Text(text) => text.clone(),
                tml::Span::Image {
                    index,
                    width,
                    height,
                    num_tokens,
                } => format!(
                    "<InklingImage index={index} width={width} height={height} tokens={num_tokens}>"
                ),
            };
            if part.len() > self.limits.max_rendered_bytes.saturating_sub(text.len()) {
                return Err(EngineError::invalid_request(
                    "Inkling render",
                    "rendered byte limit exceeded",
                ));
            }
            text.push_str(&part);
        }
        if !encoded.images.is_empty() && media_identity.is_empty() {
            return Err(EngineError::invalid_request(
                "Inkling images",
                "image payload identities must be bound before rendering",
            ));
        }
        let mut extra_identity = effort.to_bits().to_le_bytes().to_vec();
        extra_identity.extend_from_slice(media_identity);
        let binding = RenderingBinding {
            profile_id: context.profile_id(),
            artifact_id: &data.specification.id,
            template: inkling::template::CHAT_TEMPLATE,
            template_sha256: data.specification.template_sha256,
            artifact_manifest_sha256: data.manifest_sha256,
        };
        let rendered = rendering::finish_token_render(
            context,
            &binding,
            &data.tokenizer,
            text,
            encoded.tokens,
            crate::types::RendererIdentity {
                implementation: "inkling-tml-v0".into(),
                version: "1;golden=tml-renderers-0.5.0".into(),
            },
            &extra_identity,
        )?;
        Ok(InklingRenderParts {
            rendered,
            images: encoded.images,
        })
    }

    pub(super) fn inkling_decoder(
        &self,
        registry: &Registry,
        profile: &ModelProfileId,
        allocation: Option<ParserAllocation>,
    ) -> Result<Box<dyn TextDecoder>, EngineError> {
        if self.tool_call_parsing != allocation.is_some() {
            return Err(EngineError::invalid_request(
                "Inkling parser storage",
                "tool mode must own its admitted allocation",
            ));
        }
        let data = self.data(registry.resolve_profile(profile)?.artifact())?;
        Ok(Box::new(InklingTextDecoder {
            parser: Some(
                tml::Parser::new(tml::ParserLimits {
                    max_output_bytes: self.limits.max_rendered_bytes,
                    max_message_bytes: self
                        .limits
                        .max_input_bytes
                        .min(self.limits.max_rendered_bytes),
                    max_calls: 32,
                    max_messages: self.limits.max_messages,
                    max_json_depth: 64,
                })
                .map_err(inkling_protocol_error)?,
            ),
            tokenizer: Arc::clone(&data.tokenizer),
            byte_decoder: Arc::clone(&data.byte_decoder),
            max_token_bytes: self.limits.max_token_bytes,
            allocation,
            completed: None,
            finished: false,
        }))
    }
}

struct InklingTextDecoder {
    parser: Option<tml::Parser>,
    tokenizer: Arc<PinnedTokenizer>,
    byte_decoder: Arc<BTreeMap<char, u8>>,
    max_token_bytes: usize,
    allocation: Option<ParserAllocation>,
    completed: Option<crate::parser_allocation::FrozenParserAllocation>,
    finished: bool,
}
impl InklingTextDecoder {
    fn feed(&mut self, token: u32) -> Result<Vec<tml::Event>, EngineError> {
        let result = self.feed_inner(token);
        if result.is_err() {
            // Detokenization errors are failures too: never leave earlier
            // tentative proposals accessible through a later finish call.
            self.parser = None;
            self.allocation = None;
            self.completed = None;
        }
        result
    }
    fn feed_inner(&mut self, token: u32) -> Result<Vec<tml::Event>, EngineError> {
        if self.finished {
            return Err(internal("Inkling token after decoder finish"));
        }
        let mut bytes = Vec::new();
        if token < 199999 {
            let spelling = self
                .tokenizer
                .tokenizer()
                .id_to_token(token)
                .ok_or_else(|| inkling_protocol_error("unknown ordinary token"))?;
            if spelling.len() > self.max_token_bytes {
                return Err(inkling_protocol_error("token spelling exceeds limit"));
            }
            for ch in spelling.chars() {
                bytes.push(
                    *self
                        .byte_decoder
                        .get(&ch)
                        .ok_or_else(|| inkling_protocol_error("unsupported ByteLevel alphabet"))?,
                );
            }
        }
        self.parser
            .as_mut()
            .ok_or_else(|| internal("missing Inkling parser"))?
            .push(token, &bytes)
            .map_err(inkling_protocol_error)
    }
    fn complete(&mut self) -> Result<(), EngineError> {
        if self.finished {
            return Ok(());
        }
        self.finished = true;
        let parts = self
            .parser
            .take()
            .ok_or_else(|| internal("missing Inkling parser"))?
            .finish()
            .map_err(inkling_protocol_error)?;
        for part in parts {
            match part {
                tml::ParsedContent::ToolCall(call) => {
                    let allocation = self.allocation.as_mut().ok_or_else(|| {
                        EngineError::unsupported(
                            "Inkling tool output",
                            "tool parser was not admitted",
                        )
                    })?;
                    let args =
                        serde_json::to_vec(&call.arguments).map_err(inkling_protocol_error)?;
                    {
                        let spaces = allocation.workspaces();
                        if call.name.len() > spaces.decoded.len() || args.len() > spaces.call.len()
                        {
                            return Err(inkling_protocol_error(
                                "proposal scratch capacity exceeded",
                            ));
                        }
                        spaces.decoded[..call.name.len()].copy_from_slice(call.name.as_bytes());
                        spaces.call[..args.len()].copy_from_slice(&args);
                    }
                    allocation
                        .commit_validated_call(
                            call.name.len(),
                            0..call.name.len(),
                            args.len(),
                            0..args.len(),
                        )
                        .map_err(inkling_protocol_error)?;
                }
                tml::ParsedContent::ToolText(_) => {
                    return Err(EngineError::unsupported(
                        "Inkling text tool invocation",
                        "structured named JSON calls are required for executable proposals",
                    ));
                }
                _ => {}
            }
        }
        if let Some(allocation) = self.allocation.take() {
            self.completed = Some(allocation.freeze());
        }
        Ok(())
    }
}
impl TextDecoder for InklingTextDecoder {
    fn is_sequence_complete(&self) -> bool {
        self.parser.as_ref().is_some_and(tml::Parser::is_complete)
    }
    fn observe_eos(&mut self, token: u32) -> Result<(), EngineError> {
        if token != tml::END_SAMPLING {
            return Err(inkling_protocol_error("wrong Inkling EOS"));
        }
        self.feed(token).map(|_| ())
    }
    fn push(&mut self, token: u32) -> Result<String, EngineError> {
        Ok(self
            .feed(token)?
            .into_iter()
            .filter_map(|e| match e {
                tml::Event::TextDelta(s) | tml::Event::ToolErrorDelta(s) => Some(s),
                tml::Event::ThinkingDelta(_) => None,
            })
            .collect())
    }
    fn finish(&mut self) -> Result<String, EngineError> {
        self.complete()?;
        Ok(String::new())
    }
    fn push_blocks(
        &mut self,
        token: u32,
    ) -> Result<Vec<crate::types::GenerationOutputBlock>, EngineError> {
        Ok(self
            .feed(token)?
            .into_iter()
            .map(|e| match e {
                tml::Event::TextDelta(s) | tml::Event::ToolErrorDelta(s) => {
                    crate::types::GenerationOutputBlock::Text(s)
                }
                tml::Event::ThinkingDelta(s) => crate::types::GenerationOutputBlock::Thinking(s),
            })
            .collect())
    }
    fn finish_blocks(&mut self) -> Result<Vec<crate::types::GenerationOutputBlock>, EngineError> {
        self.complete()?;
        Ok(Vec::new())
    }
    fn take_parser_proposals(
        &mut self,
    ) -> Option<crate::parser_allocation::FrozenParserAllocation> {
        self.completed.take()
    }
}

#[cfg(test)]
mod inkling_protocol_tests {
    use super::*;
    use crate::{
        admission::AdmissionController, parser_allocation::ParserAllocationLimits,
        types::GenerationOutputBlock,
    };
    use serde_json::Value;

    fn decoder(storage: Option<ParserAllocation>) -> InklingTextDecoder {
        let vocab: serde_json::Map<String, Value> = (32u8..=126)
            .map(|c| ((c as char).to_string(), Value::from(c)))
            .collect();
        let source=serde_json::to_vec(&serde_json::json!({
            "version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,
            "pre_tokenizer":null,"post_processor":null,"decoder":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false},
            "model":{"type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":null,"end_of_word_suffix":null,"fuse_unk":false,"byte_fallback":false,"vocab":vocab,"merges":[]}
        })).unwrap();
        InklingTextDecoder {
            parser: Some(tml::Parser::new(tml::ParserLimits::default()).unwrap()),
            tokenizer: Arc::new(
                PinnedTokenizer::from_pinned_json(&source, digest(&source), source.len()).unwrap(),
            ),
            byte_decoder: Arc::new(byte_decoder_map()),
            max_token_bytes: 1024,
            allocation: storage,
            completed: None,
            finished: false,
        }
    }
    fn text(d: &mut InklingTextDecoder, s: &str) {
        for b in s.bytes() {
            d.push_blocks(u32::from(b)).unwrap();
        }
    }
    fn storage() -> (AdmissionController, ParserAllocation) {
        let limits = ParserAllocationLimits {
            carry_bytes: 32,
            call_bytes: 4096,
            decoded_bytes: 4096,
            depth: 32,
            keys: 256,
            nodes: 512,
            proposal_bytes: 8192,
            calls: 8,
        };
        let bytes = ParserAllocation::required_bytes(limits).unwrap();
        let admission = AdmissionController::new(bytes).unwrap();
        let mut grant = admission.reserve_grant("Inkling test", &[bytes]).unwrap();
        let allocation = ParserAllocation::from_grant(&mut grant, limits).unwrap();
        (admission, allocation)
    }
    #[test]
    fn engine_decoder_keeps_reasoning_distinct_and_consumes_eos_once() {
        let mut d = decoder(None);
        d.push_blocks(tml::MODEL).unwrap();
        d.push_blocks(tml::THINKING).unwrap();
        assert_eq!(
            d.push_blocks(u32::from(b'A')).unwrap(),
            vec![GenerationOutputBlock::Thinking("A".into())]
        );
        d.push_blocks(tml::END_MESSAGE).unwrap();
        d.push_blocks(tml::MODEL).unwrap();
        d.push_blocks(tml::TEXT).unwrap();
        assert_eq!(
            d.push_blocks(u32::from(b'B')).unwrap(),
            vec![GenerationOutputBlock::Text("B".into())]
        );
        d.push_blocks(tml::END_MESSAGE).unwrap();
        assert!(!d.is_sequence_complete());
        d.observe_eos(tml::END_SAMPLING).unwrap();
        assert!(d.is_sequence_complete());
        assert!(d.finish_blocks().unwrap().is_empty());
        assert!(d.take_parser_proposals().is_none());
    }
    #[test]
    fn tool_proposals_publish_only_after_clean_stop_and_retain_the_grant() {
        let (admission, allocation) = storage();
        let mut d = decoder(Some(allocation));
        d.push_blocks(tml::MODEL).unwrap();
        text(&mut d, "weather");
        d.push_blocks(tml::INVOKE_JSON).unwrap();
        text(&mut d, r#"{"name":"weather","args":{"city":"Paris"}}"#);
        d.push_blocks(tml::END_MESSAGE).unwrap();
        assert!(d.take_parser_proposals().is_none());
        d.observe_eos(tml::END_SAMPLING).unwrap();
        d.finish_blocks().unwrap();
        let batch = d.take_parser_proposals().unwrap();
        assert!(d.take_parser_proposals().is_none());
        assert_eq!(batch.proposal_count(), 1);
        assert_eq!(batch.proposal(0).unwrap().name, "weather");
        drop(d);
        assert!(admission.snapshot().unwrap().reserved_bytes() > 0);
        drop(batch);
        assert_eq!(admission.snapshot().unwrap().reserved_bytes(), 0);
    }
    #[test]
    fn truncated_tool_output_releases_storage_without_a_batch() {
        let (admission, allocation) = storage();
        let mut d = decoder(Some(allocation));
        d.push_blocks(tml::MODEL).unwrap();
        text(&mut d, "weather");
        d.push_blocks(tml::INVOKE_JSON).unwrap();
        text(&mut d, r#"{"name":"weather","args":{}}"#);
        d.push_blocks(tml::END_MESSAGE).unwrap();
        assert!(d.finish_blocks().is_err());
        assert!(d.take_parser_proposals().is_none());
        drop(d);
        assert_eq!(admission.snapshot().unwrap().reserved_bytes(), 0);
    }
}
