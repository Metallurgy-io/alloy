use inkling::protocol::*;
use serde_json::{Value, json};

fn fixture() -> Value {
    serde_json::from_str(r########"{
  "image_cases": [
    {
      "height": 40,
      "spans": [
        {
          "special": 200002
        },
        {
          "special": 200004
        },
        {
          "text": "Thinking effort level: 0.9"
        },
        {
          "special": 200010
        },
        {
          "special": 200000
        },
        {
          "special": 200005
        },
        {
          "image": {
            "height": 40,
            "num_tokens": 1,
            "width": 40
          }
        },
        {
          "special": 200010
        }
      ],
      "width": 40
    },
    {
      "height": 80,
      "spans": [
        {
          "special": 200002
        },
        {
          "special": 200004
        },
        {
          "text": "Thinking effort level: 0.9"
        },
        {
          "special": 200010
        },
        {
          "special": 200000
        },
        {
          "special": 200005
        },
        {
          "image": {
            "height": 80,
            "num_tokens": 6,
            "width": 120
          }
        },
        {
          "special": 200010
        }
      ],
      "width": 120
    },
    {
      "height": 41,
      "spans": [
        {
          "special": 200002
        },
        {
          "special": 200004
        },
        {
          "text": "Thinking effort level: 0.9"
        },
        {
          "special": 200010
        },
        {
          "special": 200000
        },
        {
          "special": 200005
        },
        {
          "image": {
            "height": 41,
            "num_tokens": 4,
            "width": 41
          }
        },
        {
          "special": 200010
        }
      ],
      "width": 41
    },
    {
      "height": 4096,
      "spans": [
        {
          "special": 200002
        },
        {
          "special": 200004
        },
        {
          "text": "Thinking effort level: 0.9"
        },
        {
          "special": 200010
        },
        {
          "special": 200000
        },
        {
          "special": 200005
        },
        {
          "image": {
            "height": 4096,
            "num_tokens": 10609,
            "width": 4096
          }
        },
        {
          "special": 200010
        }
      ],
      "width": 4096
    }
  ],
  "ordinary": {
    "Answer": [
      3256
    ],
    "Call complex": [
      4122,
      150857
    ],
    "Continue": [
      107750
    ],
    "First": [
      2976
    ],
    "Hello 東京 👋": [
      32269,
      220,
      118229,
      220,
      80391
    ],
    "Hello 東京 👋 <|message_model|>": [
      32269,
      220,
      118229,
      220,
      80391,
      196982,
      91,
      65752,
      62,
      1119,
      91,
      29
    ],
    "Need weather": [
      33175,
      154046
    ],
    "System A": [
      1965,
      149897
    ],
    "System B": [
      1965,
      149939
    ],
    "Thanks": [
      78028
    ],
    "Think": [
      34182
    ],
    "Thinking effort level: 0": [
      34182,
      279,
      154554,
      150628,
      25,
      220,
      15
    ],
    "Thinking effort level: 0.02": [
      34182,
      279,
      154554,
      150628,
      25,
      220,
      15,
      13,
      68661
    ],
    "Thinking effort level: 0.12": [
      34182,
      279,
      154554,
      150628,
      25,
      220,
      15,
      13,
      68040
    ],
    "Thinking effort level: 0.14": [
      34182,
      279,
      154554,
      150628,
      25,
      220,
      15,
      13,
      68084
    ],
    "Thinking effort level: 0.9": [
      34182,
      279,
      154554,
      150628,
      25,
      220,
      15,
      13,
      24
    ],
    "Thinking effort level: 0.99": [
      34182,
      279,
      154554,
      150628,
      25,
      220,
      15,
      13,
      68436
    ],
    "Thinking effort level: 1": [
      34182,
      279,
      154554,
      150628,
      25,
      220,
      16
    ],
    "[{\"description\":\"Get weather\",\"name\":\"weather\",\"parameters\":{\"properties\":{\"city\":{\"type\":\"string\"}},\"required\":[\"city\"],\"type\":\"object\"},\"type\":\"function\"}]": [
      58,
      90,
      1,
      70469,
      1,
      25,
      1,
      2131,
      154046,
      1,
      11,
      1,
      930,
      1,
      25,
      1,
      30847,
      1,
      11,
      1,
      71968,
      1,
      25,
      90,
      1,
      71961,
      1,
      25,
      90,
      1,
      2958,
      1,
      25,
      90,
      1,
      1008,
      1,
      25,
      1,
      1485,
      1,
      92,
      92,
      11,
      1,
      69812,
      1,
      25,
      58,
      1,
      2958,
      1,
      60,
      11,
      1,
      1008,
      1,
      25,
      1,
      3156,
      1,
      92,
      11,
      1,
      1008,
      1,
      25,
      1,
      36404,
      1,
      92,
      60
    ],
    "complex": [
      32744
    ],
    "tool_declare": [
      2251,
      62,
      76529
    ],
    "weather": [
      30847
    ],
    "weather?": [
      30847,
      30
    ],
    "{\"c\":20}": [
      90,
      1,
      66,
      1,
      25,
      68020,
      92
    ],
    "{\"name\":\"complex\",\"args\":{\"big\":9007199254740993,\"float\":1e-7,\"negative_zero\":-0.0,\"nested\":{\"β\":[true,\"line\\nquote\\\"\\\\\"]},\"z\":null}}": [
      90,
      1,
      930,
      1,
      25,
      1,
      32744,
      1,
      11,
      1,
      70747,
      1,
      25,
      90,
      1,
      3197,
      1,
      25,
      72563,
      103034,
      100987,
      95009,
      103679,
      18,
      11,
      1,
      2546,
      1,
      25,
      16,
      68,
      12,
      22,
      11,
      1,
      72571,
      62,
      2856,
      1,
      25,
      12,
      15,
      13,
      15,
      11,
      1,
      112324,
      1,
      25,
      90,
      1,
      5356,
      1,
      25,
      58,
      1750,
      11,
      1,
      909,
      59,
      77,
      31000,
      59,
      1,
      68566,
      1,
      60,
      92,
      11,
      1,
      89,
      1,
      25,
      2451,
      92,
      92
    ],
    "{\"name\":\"weather\",\"args\":{\"city\":\"東京\"}}": [
      90,
      1,
      930,
      1,
      25,
      1,
      30847,
      1,
      11,
      1,
      70747,
      1,
      25,
      90,
      1,
      2958,
      1,
      25,
      1,
      118229,
      1,
      92,
      92
    ]
  },
  "output_cases": [
    {
      "name": "text",
      "parsed": [
        {
          "content": "Hello 東京 👋",
          "role": "assistant"
        }
      ],
      "spans": [
        {
          "special": 200001
        },
        {
          "special": 200004
        },
        {
          "text": "Hello 東京 👋"
        },
        {
          "special": 200010
        },
        {
          "special": 200006
        }
      ],
      "token_bytes": [
        [],
        [],
        [
          72,
          101,
          108,
          108,
          111
        ],
        [
          32
        ],
        [
          230,
          157,
          177,
          228,
          186,
          172
        ],
        [
          32
        ],
        [
          240,
          159,
          145,
          139
        ],
        [],
        []
      ],
      "tokens": [
        200001,
        200004,
        32269,
        220,
        118229,
        220,
        80391,
        200010,
        200006
      ]
    },
    {
      "name": "thinking_text",
      "parsed": [
        {
          "content": "Answer",
          "reasoning_content": "Think",
          "role": "assistant"
        }
      ],
      "spans": [
        {
          "special": 200001
        },
        {
          "special": 200008
        },
        {
          "text": "Think"
        },
        {
          "special": 200010
        },
        {
          "special": 200001
        },
        {
          "special": 200004
        },
        {
          "text": "Answer"
        },
        {
          "special": 200010
        },
        {
          "special": 200006
        }
      ],
      "token_bytes": [
        [],
        [],
        [
          84,
          104,
          105,
          110,
          107
        ],
        [],
        [],
        [],
        [
          65,
          110,
          115,
          119,
          101,
          114
        ],
        [],
        []
      ],
      "tokens": [
        200001,
        200008,
        34182,
        200010,
        200001,
        200004,
        3256,
        200010,
        200006
      ]
    },
    {
      "name": "tool_call",
      "parsed": [
        {
          "content": null,
          "reasoning_content": "Need weather",
          "role": "assistant",
          "tool_calls": [
            {
              "function": {
                "arguments": "{\"city\": \"\\u6771\\u4eac\"}",
                "name": "weather"
              },
              "id": "functions.weather:1",
              "type": "function"
            }
          ]
        }
      ],
      "spans": [
        {
          "special": 200001
        },
        {
          "special": 200008
        },
        {
          "text": "Need weather"
        },
        {
          "special": 200010
        },
        {
          "special": 200001
        },
        {
          "text": "weather"
        },
        {
          "special": 200049
        },
        {
          "text": "{\"name\":\"weather\",\"args\":{\"city\":\"東京\"}}"
        },
        {
          "special": 200010
        },
        {
          "special": 200006
        }
      ],
      "token_bytes": [
        [],
        [],
        [
          78,
          101,
          101,
          100
        ],
        [
          32,
          119,
          101,
          97,
          116,
          104,
          101,
          114
        ],
        [],
        [],
        [
          119,
          101,
          97,
          116,
          104,
          101,
          114
        ],
        [],
        [
          123
        ],
        [
          34
        ],
        [
          110,
          97,
          109,
          101
        ],
        [
          34
        ],
        [
          58
        ],
        [
          34
        ],
        [
          119,
          101,
          97,
          116,
          104,
          101,
          114
        ],
        [
          34
        ],
        [
          44
        ],
        [
          34
        ],
        [
          97,
          114,
          103,
          115
        ],
        [
          34
        ],
        [
          58
        ],
        [
          123
        ],
        [
          34
        ],
        [
          99,
          105,
          116,
          121
        ],
        [
          34
        ],
        [
          58
        ],
        [
          34
        ],
        [
          230,
          157,
          177,
          228,
          186,
          172
        ],
        [
          34
        ],
        [
          125
        ],
        [
          125
        ],
        [],
        []
      ],
      "tokens": [
        200001,
        200008,
        33175,
        154046,
        200010,
        200001,
        30847,
        200049,
        90,
        1,
        930,
        1,
        25,
        1,
        30847,
        1,
        11,
        1,
        70747,
        1,
        25,
        90,
        1,
        2958,
        1,
        25,
        1,
        118229,
        1,
        92,
        92,
        200010,
        200006
      ]
    }
  ],
  "reference": {
    "cookbook_revision": "f06f3613813f4d792e173f58eb2f22442c951bb0",
    "model_revision": "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9",
    "package": "tml-renderers",
    "renderer": "Inkling2",
    "tokenizer": "H200kBaseChatTokenizer",
    "version": "0.5.0"
  },
  "render_cases": [
    {
      "effort": 0.0,
      "messages": [
        {
          "content": "System A",
          "role": "system"
        },
        {
          "content": "System B",
          "role": "system"
        },
        {
          "content": "Hello 東京 👋 <|message_model|>",
          "role": "user"
        }
      ],
      "name": "system_unicode_0.0",
      "spans": [
        {
          "special": 200002
        },
        {
          "special": 200004
        },
        {
          "text": "System A"
        },
        {
          "special": 200010
        },
        {
          "special": 200002
        },
        {
          "special": 200004
        },
        {
          "text": "System B"
        },
        {
          "special": 200010
        },
        {
          "special": 200002
        },
        {
          "special": 200004
        },
        {
          "text": "Thinking effort level: 0"
        },
        {
          "special": 200010
        },
        {
          "special": 200000
        },
        {
          "special": 200004
        },
        {
          "text": "Hello 東京 👋 <|message_model|>"
        },
        {
          "special": 200010
        }
      ],
      "stop": [
        200006
      ],
      "tools": []
    },
    {
      "effort": 0.9,
      "messages": [
        {
          "content": "System A",
          "role": "system"
        },
        {
          "content": "System B",
          "role": "system"
        },
        {
          "content": "Hello 東京 👋 <|message_model|>",
          "role": "user"
        }
      ],
      "name": "system_unicode_0.9",
      "spans": [
        {
          "special": 200002
        },
        {
          "special": 200004
        },
        {
          "text": "System A"
        },
        {
          "special": 200010
        },
        {
          "special": 200002
        },
        {
          "special": 200004
        },
        {
          "text": "System B"
        },
        {
          "special": 200010
        },
        {
          "special": 200002
        },
        {
          "special": 200004
        },
        {
          "text": "Thinking effort level: 0.9"
        },
        {
          "special": 200010
        },
        {
          "special": 200000
        },
        {
          "special": 200004
        },
        {
          "text": "Hello 東京 👋 <|message_model|>"
        },
        {
          "special": 200010
        }
      ],
      "stop": [
        200006
      ],
      "tools": []
    },
    {
      "effort": 0.99,
      "messages": [
        {
          "content": "System A",
          "role": "system"
        },
        {
          "content": "System B",
          "role": "system"
        },
        {
          "content": "Hello 東京 👋 <|message_model|>",
          "role": "user"
        }
      ],
      "name": "system_unicode_0.99",
      "spans": [
        {
          "special": 200002
        },
        {
          "special": 200004
        },
        {
          "text": "System A"
        },
        {
          "special": 200010
        },
        {
          "special": 200002
        },
        {
          "special": 200004
        },
        {
          "text": "System B"
        },
        {
          "special": 200010
        },
        {
          "special": 200002
        },
        {
          "special": 200004
        },
        {
          "text": "Thinking effort level: 0.99"
        },
        {
          "special": 200010
        },
        {
          "special": 200000
        },
        {
          "special": 200004
        },
        {
          "text": "Hello 東京 👋 <|message_model|>"
        },
        {
          "special": 200010
        }
      ],
      "stop": [
        200006
      ],
      "tools": []
    },
    {
      "effort": 0.005,
      "messages": [],
      "name": "effort_round_0.005",
      "spans": [
        {
          "special": 200002
        },
        {
          "special": 200004
        },
        {
          "text": "Thinking effort level: 0"
        },
        {
          "special": 200010
        }
      ],
      "stop": [
        200006
      ],
      "tools": []
    },
    {
      "effort": 0.015,
      "messages": [],
      "name": "effort_round_0.015",
      "spans": [
        {
          "special": 200002
        },
        {
          "special": 200004
        },
        {
          "text": "Thinking effort level: 0.02"
        },
        {
          "special": 200010
        }
      ],
      "stop": [
        200006
      ],
      "tools": []
    },
    {
      "effort": 0.125,
      "messages": [],
      "name": "effort_round_0.125",
      "spans": [
        {
          "special": 200002
        },
        {
          "special": 200004
        },
        {
          "text": "Thinking effort level: 0.12"
        },
        {
          "special": 200010
        }
      ],
      "stop": [
        200006
      ],
      "tools": []
    },
    {
      "effort": 0.135,
      "messages": [],
      "name": "effort_round_0.135",
      "spans": [
        {
          "special": 200002
        },
        {
          "special": 200004
        },
        {
          "text": "Thinking effort level: 0.14"
        },
        {
          "special": 200010
        }
      ],
      "stop": [
        200006
      ],
      "tools": []
    },
    {
      "effort": 0.995,
      "messages": [],
      "name": "effort_round_0.995",
      "spans": [
        {
          "special": 200002
        },
        {
          "special": 200004
        },
        {
          "text": "Thinking effort level: 1"
        },
        {
          "special": 200010
        }
      ],
      "stop": [
        200006
      ],
      "tools": []
    },
    {
      "effort": 0.9,
      "messages": [
        {
          "content": "First",
          "role": "user"
        },
        {
          "content": "Answer",
          "reasoning_content": "Think",
          "role": "assistant"
        },
        {
          "content": "Continue",
          "role": "user"
        }
      ],
      "name": "multi_turn",
      "spans": [
        {
          "special": 200002
        },
        {
          "special": 200004
        },
        {
          "text": "Thinking effort level: 0.9"
        },
        {
          "special": 200010
        },
        {
          "special": 200000
        },
        {
          "special": 200004
        },
        {
          "text": "First"
        },
        {
          "special": 200010
        },
        {
          "special": 200001
        },
        {
          "special": 200008
        },
        {
          "text": "Think"
        },
        {
          "special": 200010
        },
        {
          "special": 200001
        },
        {
          "special": 200004
        },
        {
          "text": "Answer"
        },
        {
          "special": 200010
        },
        {
          "special": 200006
        },
        {
          "special": 200000
        },
        {
          "special": 200004
        },
        {
          "text": "Continue"
        },
        {
          "special": 200010
        }
      ],
      "stop": [
        200006
      ],
      "tools": []
    },
    {
      "effort": 0.9,
      "messages": [
        {
          "content": "weather?",
          "role": "user"
        },
        {
          "content": "",
          "reasoning_content": "Need weather",
          "role": "assistant",
          "tool_calls": [
            {
              "function": {
                "arguments": "{\"city\":\"東京\"}",
                "name": "weather"
              },
              "id": "call_1",
              "type": "function"
            }
          ]
        },
        {
          "content": "{\"c\":20}",
          "name": "weather",
          "role": "tool",
          "tool_call_id": "call_1"
        },
        {
          "content": "Thanks",
          "role": "user"
        }
      ],
      "name": "tool_history",
      "spans": [
        {
          "special": 200002
        },
        {
          "text": "tool_declare"
        },
        {
          "special": 200024
        },
        {
          "text": "[{\"description\":\"Get weather\",\"name\":\"weather\",\"parameters\":{\"properties\":{\"city\":{\"type\":\"string\"}},\"required\":[\"city\"],\"type\":\"object\"},\"type\":\"function\"}]"
        },
        {
          "special": 200010
        },
        {
          "special": 200002
        },
        {
          "special": 200004
        },
        {
          "text": "Thinking effort level: 0.9"
        },
        {
          "special": 200010
        },
        {
          "special": 200000
        },
        {
          "special": 200004
        },
        {
          "text": "weather?"
        },
        {
          "special": 200010
        },
        {
          "special": 200001
        },
        {
          "special": 200008
        },
        {
          "text": "Need weather"
        },
        {
          "special": 200010
        },
        {
          "special": 200001
        },
        {
          "text": "weather"
        },
        {
          "special": 200049
        },
        {
          "text": "{\"name\":\"weather\",\"args\":{\"city\":\"東京\"}}"
        },
        {
          "special": 200010
        },
        {
          "special": 200006
        },
        {
          "special": 200003
        },
        {
          "text": "weather"
        },
        {
          "special": 200004
        },
        {
          "text": "{\"c\":20}"
        },
        {
          "special": 200010
        },
        {
          "special": 200000
        },
        {
          "special": 200004
        },
        {
          "text": "Thanks"
        },
        {
          "special": 200010
        }
      ],
      "stop": [
        200006
      ],
      "tools": [
        {
          "function": {
            "description": "Get weather",
            "name": "weather",
            "parameters": {
              "properties": {
                "city": {
                  "type": "string"
                }
              },
              "required": [
                "city"
              ],
              "type": "object"
            }
          },
          "type": "function"
        }
      ]
    },
    {
      "effort": 0.9,
      "messages": [
        {
          "content": "weather?",
          "role": "user"
        },
        {
          "content": "",
          "reasoning_content": "Need weather",
          "role": "assistant",
          "tool_calls": [
            {
              "function": {
                "arguments": "{\"city\":\"東京\"}",
                "name": "weather"
              },
              "id": "call_1",
              "type": "function"
            }
          ]
        },
        {
          "content": "",
          "name": "weather",
          "role": "tool",
          "tool_call_id": "call_1"
        },
        {
          "content": "Thanks",
          "role": "user"
        }
      ],
      "name": "tool_skeleton",
      "spans": [
        {
          "special": 200002
        },
        {
          "text": "tool_declare"
        },
        {
          "special": 200024
        },
        {
          "text": "[{\"description\":\"Get weather\",\"name\":\"weather\",\"parameters\":{\"properties\":{\"city\":{\"type\":\"string\"}},\"required\":[\"city\"],\"type\":\"object\"},\"type\":\"function\"}]"
        },
        {
          "special": 200010
        },
        {
          "special": 200002
        },
        {
          "special": 200004
        },
        {
          "text": "Thinking effort level: 0.9"
        },
        {
          "special": 200010
        },
        {
          "special": 200000
        },
        {
          "special": 200004
        },
        {
          "text": "weather?"
        },
        {
          "special": 200010
        },
        {
          "special": 200001
        },
        {
          "special": 200008
        },
        {
          "text": "Need weather"
        },
        {
          "special": 200010
        },
        {
          "special": 200001
        },
        {
          "text": "weather"
        },
        {
          "special": 200049
        },
        {
          "text": "{\"name\":\"weather\",\"args\":{\"city\":\"東京\"}}"
        },
        {
          "special": 200010
        },
        {
          "special": 200006
        },
        {
          "special": 200003
        },
        {
          "text": "weather"
        },
        {
          "special": 200004
        },
        {
          "special": 200010
        },
        {
          "special": 200000
        },
        {
          "special": 200004
        },
        {
          "text": "Thanks"
        },
        {
          "special": 200010
        }
      ],
      "stop": [
        200006
      ],
      "tools": [
        {
          "function": {
            "description": "Get weather",
            "name": "weather",
            "parameters": {
              "properties": {
                "city": {
                  "type": "string"
                }
              },
              "required": [
                "city"
              ],
              "type": "object"
            }
          },
          "type": "function"
        }
      ]
    },
    {
      "effort": 0.9,
      "messages": [
        {
          "content": "Call complex",
          "role": "user"
        },
        {
          "content": "",
          "role": "assistant",
          "tool_calls": [
            {
              "function": {
                "arguments": "{\"z\": null, \"float\": 1e-07, \"negative_zero\": -0.0, \"big\": 9007199254740993, \"nested\": {\"β\": [true, \"line\\nquote\\\"\\\\\"]}}",
                "name": "complex"
              },
              "id": "call_x",
              "type": "function"
            }
          ]
        }
      ],
      "name": "complex_arguments",
      "spans": [
        {
          "special": 200002
        },
        {
          "special": 200004
        },
        {
          "text": "Thinking effort level: 0.9"
        },
        {
          "special": 200010
        },
        {
          "special": 200000
        },
        {
          "special": 200004
        },
        {
          "text": "Call complex"
        },
        {
          "special": 200010
        },
        {
          "special": 200001
        },
        {
          "text": "complex"
        },
        {
          "special": 200049
        },
        {
          "text": "{\"name\":\"complex\",\"args\":{\"big\":9007199254740993,\"float\":1e-7,\"negative_zero\":-0.0,\"nested\":{\"β\":[true,\"line\\nquote\\\"\\\\\"]},\"z\":null}}"
        },
        {
          "special": 200010
        },
        {
          "special": 200006
        }
      ],
      "stop": [
        200006
      ],
      "tools": []
    },
    {
      "effort": 0.9,
      "messages": [],
      "name": "empty",
      "spans": [
        {
          "special": 200002
        },
        {
          "special": 200004
        },
        {
          "text": "Thinking effort level: 0.9"
        },
        {
          "special": 200010
        }
      ],
      "stop": [
        200006
      ],
      "tools": []
    }
  ]
}
"########).unwrap()
}
fn messages(v: &Value) -> Vec<Message> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|m| {
            let role: Role = serde_json::from_value(m["role"].clone()).unwrap();
            let mut content = Vec::new();
            if let Some(s) = m["reasoning_content"].as_str()
                && !s.is_empty()
            {
                content.push(Content::Thinking(s.into()));
            }
            if let Some(s) = m["content"].as_str()
                && (!s.is_empty() || content.is_empty() && m["tool_calls"].is_null())
            {
                content.push(Content::Text(s.into()));
            }
            if let Some(calls) = m["tool_calls"].as_array() {
                for c in calls {
                    content.push(Content::ToolCall {
                        name: c["function"]["name"].as_str().unwrap().into(),
                        arguments: serde_json::from_str(
                            c["function"]["arguments"].as_str().unwrap(),
                        )
                        .unwrap(),
                    });
                }
            }
            Message {
                role,
                name: m["name"].as_str().map(str::to_owned),
                content,
                end_turn: role == Role::Assistant,
            }
        })
        .collect()
}
fn spans_json(spans: &[Span]) -> Value {
    Value::Array(
        spans
            .iter()
            .map(|s| match s {
                Span::Special(id) => json!({"special":id}),
                Span::Text(s) => json!({"text":s}),
                Span::Image {
                    width,
                    height,
                    num_tokens,
                    ..
                } => json!({"image":{"width":width,"height":height,"num_tokens":num_tokens}}),
            })
            .collect(),
    )
}

#[test]
fn rendering_matches_independent_official_goldens() {
    let f = fixture();
    for c in f["render_cases"].as_array().unwrap() {
        let tools = c["tools"]
            .as_array()
            .unwrap()
            .iter()
            .map(|t| ToolSpec {
                name: t["function"]["name"].as_str().unwrap().into(),
                description: t["function"]["description"]
                    .as_str()
                    .unwrap_or_default()
                    .into(),
                parameters: t["function"]["parameters"].clone(),
            })
            .collect::<Vec<_>>();
        let spans = render(
            &messages(&c["messages"]),
            &tools,
            RenderOptions {
                effort: c["effort"].as_f64().unwrap(),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(spans_json(&spans), c["spans"], "{}", c["name"]);
        let encoded = encode_spans(&spans, 32768, |s| {
            Ok(serde_json::from_value(f["ordinary"][s].clone()).unwrap())
        })
        .unwrap();
        assert!(
            !encoded.tokens.ends_with(&[MODEL, TEXT]),
            "must not force assistant prefill"
        );
        assert_eq!(c["stop"], json!([END_SAMPLING]));
        assert!(encoded.images.is_empty());
    }
}

#[test]
fn image_spans_and_token_accounting_match_official_renderer() {
    for c in fixture()["image_cases"].as_array().unwrap() {
        let width = c["width"].as_u64().unwrap() as usize;
        let height = c["height"].as_u64().unwrap() as usize;
        let spans = render(
            &[Message {
                role: Role::User,
                name: None,
                content: vec![Content::Image {
                    index: 7,
                    width,
                    height,
                }],
                end_turn: false,
            }],
            &[],
            RenderOptions::default(),
        )
        .unwrap();
        assert_eq!(spans_json(&spans), c["spans"]);
        let encoded = encode_spans(&spans, 32768, |_| Ok(vec![1])).unwrap();
        assert_eq!(encoded.images.len(), 1);
        let image = &encoded.images[0];
        assert_eq!(image.index, 7);
        assert_eq!(
            &encoded.tokens[image.start..image.start + image.len],
            &vec![IMAGE_PLACEHOLDER; image.len]
        );
        assert_eq!(encoded.tokens[image.start - 1], IMAGE);
        assert_eq!(encoded.tokens[image.start + image.len], END_MESSAGE);
    }
}

#[test]
fn official_output_tokens_parse_with_split_utf8_and_separate_reasoning() {
    let f = fixture();
    for c in f["output_cases"].as_array().unwrap() {
        let mut p = Parser::new(ParserLimits::default()).unwrap();
        let mut events = Vec::new();
        for (token, bytes) in c["tokens"]
            .as_array()
            .unwrap()
            .iter()
            .zip(c["token_bytes"].as_array().unwrap())
        {
            let bytes: Vec<u8> = serde_json::from_value(bytes.clone()).unwrap();
            events.extend(p.push(token.as_u64().unwrap() as u32, &bytes).unwrap());
        }
        assert!(p.is_complete());
        let output = p.finish().unwrap();
        let expected = &c["parsed"][0];
        let text = output
            .iter()
            .filter_map(|x| {
                if let ParsedContent::Text(s) = x {
                    Some(s.as_str())
                } else {
                    None
                }
            })
            .collect::<String>();
        let thinking = output
            .iter()
            .filter_map(|x| {
                if let ParsedContent::Thinking(s) = x {
                    Some(s.as_str())
                } else {
                    None
                }
            })
            .collect::<String>();
        assert_eq!(text, expected["content"].as_str().unwrap_or_default());
        assert_eq!(
            thinking,
            expected["reasoning_content"].as_str().unwrap_or_default()
        );
        let emitted = events
            .iter()
            .filter_map(|e| {
                if let Event::TextDelta(s) = e {
                    Some(s.as_str())
                } else {
                    None
                }
            })
            .collect::<String>();
        assert_eq!(emitted, text);
        let calls = output
            .iter()
            .filter_map(|p| {
                if let ParsedContent::ToolCall(c) = p {
                    Some(c)
                } else {
                    None
                }
            })
            .collect::<Vec<_>>();
        let expected_calls = expected["tool_calls"]
            .as_array()
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        assert_eq!(calls.len(), expected_calls.len());
        for (actual, expected) in calls.iter().zip(expected_calls) {
            assert_eq!(actual.name, expected["function"]["name"]);
            assert_eq!(
                Value::Object(actual.arguments.clone()),
                serde_json::from_str::<Value>(expected["function"]["arguments"].as_str().unwrap())
                    .unwrap()
            );
        }
    }
}

fn raw_call(
    body: &str,
    limits: ParserLimits,
) -> std::result::Result<Vec<ParsedContent>, ProtocolError> {
    let mut p = Parser::new(limits)?;
    p.push(MODEL, &[])?;
    p.push(1, b"weather")?;
    p.push(INVOKE_JSON, &[])?;
    p.push(2, body.as_bytes())?;
    p.push(END_MESSAGE, &[])?;
    p.push(END_SAMPLING, &[])?;
    p.finish()
}
#[test]
fn malformed_calls_and_truncation_never_publish_proposals() {
    for bad in [
        r#"{"name":"weather","name":"other","args":{}}"#,
        r#"{"name":"weather","args":{"x":1,"x":2}}"#,
        r#"{"name":"other","args":{}}"#,
        r#"{"name":"weather","args":[]}"#,
        r#"{"name":"weather","args":{},"extra":0}"#,
    ] {
        assert!(raw_call(bad, ParserLimits::default()).is_err(), "{bad}");
    }
    assert!(
        raw_call(
            r#"{"name":"weather","args":{"a":{"b":1}}}"#,
            ParserLimits {
                max_json_depth: 2,
                ..Default::default()
            }
        )
        .is_err()
    );
    let f = fixture();
    let c = &f["output_cases"][2];
    for end in 0..c["tokens"].as_array().unwrap().len() {
        let mut p = Parser::new(ParserLimits::default()).unwrap();
        for i in 0..end {
            let bytes: Vec<u8> = serde_json::from_value(c["token_bytes"][i].clone()).unwrap();
            p.push(c["tokens"][i].as_u64().unwrap() as u32, &bytes)
                .unwrap();
        }
        assert!(p.finish().is_err(), "truncated at {end}");
    }
}

#[test]
fn bounds_and_protocol_poisoning_are_enforced() {
    for effort in [f64::NAN, f64::INFINITY, -0.1, 1.0] {
        assert_eq!(
            render(
                &[],
                &[],
                RenderOptions {
                    effort,
                    ..Default::default()
                }
            )
            .unwrap_err(),
            ProtocolError::InvalidEffort
        );
    }
    assert!(
        encode_spans(&[Span::Text("literal control".into())], 10, |_| Ok(vec![
            MODEL
        ]))
        .is_err()
    );
    assert!(
        encode_spans(&[Span::Special(USER), Span::Special(TEXT)], 1, |_| Ok(
            vec![]
        ))
        .is_err()
    );
    let mut p = Parser::new(ParserLimits {
        max_output_bytes: 20,
        max_message_bytes: 4,
        ..Default::default()
    })
    .unwrap();
    p.push(MODEL, &[]).unwrap();
    p.push(TEXT, &[]).unwrap();
    assert!(p.push(1, b"12345").is_err());
    assert_eq!(p.push(1, b"x").unwrap_err(), ProtocolError::Failed);
    assert!(p.finish().is_err());
    let mut p = Parser::new(ParserLimits::default()).unwrap();
    p.push(MODEL, &[]).unwrap();
    p.push(TEXT, &[]).unwrap();
    p.push(1, &[0xe6]).unwrap();
    assert_eq!(
        p.push(END_MESSAGE, &[]).unwrap_err(),
        ProtocolError::InvalidUtf8
    );
    let mut p = Parser::new(ParserLimits::default()).unwrap();
    assert!(p.push(USER, &[]).is_err());
    assert!(p.finish().is_err());
    let mut p = Parser::new(ParserLimits::default()).unwrap();
    p.push(END_SAMPLING, &[]).unwrap();
    assert!(p.push(MODEL, &[]).is_err());
    assert!(p.finish().is_err());
}

#[test]
fn filled_tool_result_stays_inside_ordinary_byte_projection_bound() {
    let f = fixture();
    let tokens = |name: &str| -> Vec<u32> {
        f["render_cases"]
            .as_array()
            .unwrap()
            .iter()
            .find(|c| c["name"] == name)
            .unwrap()["spans"]
            .as_array()
            .unwrap()
            .iter()
            .flat_map(|span| {
                if let Some(id) = span["special"].as_u64() {
                    vec![id as u32]
                } else {
                    serde_json::from_value::<Vec<u32>>(
                        f["ordinary"][span["text"].as_str().unwrap()].clone(),
                    )
                    .unwrap()
                }
            })
            .collect()
    };
    let skeleton = tokens("tool_skeleton");
    let filled = tokens("tool_history");
    let body_bytes = r#"{"c":20}"#.len();
    assert!(filled.len() <= skeleton.len() + body_bytes);
    assert_eq!(
        filled.iter().filter(|&&id| id >= 199999).count(),
        skeleton.iter().filter(|&&id| id >= 199999).count()
    );
}
