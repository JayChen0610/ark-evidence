"""Reviewed lookup cards. Line numbers refer only to the pinned source revisions.

The first line is the navigation target. Other lines support the value, its
conditions and the setup note. A blank default in the source is never read as null.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Field:
    default: str
    hint: str
    lines: tuple[int, ...]
    doc: str = "chat-api"


MISSING = "文档未注明"
REQUIRED = "必填，文档未注明默认值"
MODEL = "因模型而异"
FLOW = "function-calling"
AUTH = "base-url-and-authentication"
BURST = "traffic-burst-handling-best-practices"
ENV = "environment-variable-configuration-guide"
KEYS = "manage-api-keys"

FIELDS = {
    "temperature": Field(
        "1.0",
        "可调模型的范围是 [0, 2]，值越低输出越集中。通常只调它与 top_p 中的一项。部分型号会忽略手动设置、固定为 1.0 或在传入其他值时报错，见引文。",
        (1309, 1313, 1315, 1325, 1319, 1321, 1323),
    ),
    "top_p": Field(
        "0.7",
        "通用范围 [0, 1]，通常只调它与 temperature 中的一项。部分型号固定为 0.95 或另有默认值，DeepSeek 的部分版本还需区分思考模式和工具使用情况。",
        (1453, 1459, 1479, 1463, 1465, 1467, 1469, 1471, 1477),
    ),
    "max_tokens": Field(
        "4096",
        "填整数，通常限制回答 token 数。引文所列特定版本会计入思维链，默认值为 262144 或 131072。不要与 max_completion_tokens 同设。",
        (1109, 1111, 1115, 1117, 1119, 1093, 1099),
    ),
    "max_completion_tokens": Field(
        "部分型号为 262144 或 131072，未列统一默认值",
        "填整数，限制回答与思维链合计的 token 数。不要与 max_tokens 同设。",
        (1093, 1095, 1099, 1103, 1105),
    ),
    "model": Field(
        REQUIRED, "填写模型 ID，多个应用或精细管理场景推荐使用推理接入点 ID。", (1041, 1043, 1045)
    ),
    "messages": Field(REQUIRED, "传消息对象数组。不同模型支持的消息类型不同。", (19, 21)),
    "messages.role": Field(
        REQUIRED,
        "系统、用户、模型、工具消息分别填 system、user、assistant、tool。",
        (329, 331, 335, 317, 637, 735),
    ),
    "messages.content": Field(
        "系统消息必填，用户消息省略时按空字符串处理",
        "系统和用户消息都可以传纯文本或多模态内容。",
        (337, 339, 341, 27, 29, 31),
    ),
    "messages.name": Field(MISSING, "填写参与者名称，帮助区分不同参与者。", (621, 623, 625)),
    "messages.encrypted_content": Field(
        MISSING,
        "支持的模型需回传有效的思考加密原文。它优先于 reasoning_content。",
        (645, 647, 651, 661, 663, 667),
    ),
    "messages.reasoning_content": Field(
        MISSING,
        "传入模型消息中的思维链内容。若同时回传 encrypted_content，该字段会被忽略。",
        (675, 677, 679, 663),
    ),
    "messages.tool_calls": Field(
        MISSING, "在历史模型消息中传入工具调用对象数组。", (689, 691, 693, 629)
    ),
    "messages.tool_calls.id": Field(
        "省略或传 null 时按空字符串处理",
        "使用历史模型消息中与后续 tool_call_id 对应的调用 ID。",
        (719, 721, 723),
    ),
    "messages.tool_calls.function.arguments": Field(
        REQUIRED, "使用 JSON 字符串，调用函数前在应用中验证格式与参数。", (701, 703, 705)
    ),
    "messages.tool_calls.function.name": Field(REQUIRED, "填模型调用的函数名。", (707, 709, 711)),
    "messages.tool_call_id": Field(
        "省略或传 null 时按空字符串处理",
        "工具结果填对应历史模型消息中的 tool_calls.id。",
        (1035, 1037, 1039),
    ),
    "frequency_penalty": Field(
        "0.0",
        "支持时填 [-2.0, 2.0] 范围内的数。正值按频率惩罚重复 token。部分模型不支持或只接受 0.0。",
        (1047, 1049, 1061, 1053, 1055, 1059),
    ),
    "presence_penalty": Field(
        "0.0",
        "支持时填 [-2.0, 2.0] 范围内的数。正值惩罚已出现过的 token。部分模型不支持或只接受 0.0。",
        (1131, 1133, 1145, 1137, 1139, 1143),
    ),
    "logit_bias": Field(
        "null",
        "传 token ID 到偏差值的映射，范围 [-100, 100]。带深度思考能力的模型不支持。",
        (1063, 1067, 1077, 1079),
    ),
    "logprobs": Field(
        "false",
        "在支持该参数的模型上设为 true，可返回各输出 token 的对数概率。",
        (1081, 1087, 1091),
    ),
    "top_logprobs": Field(
        "0",
        "先开启 logprobs，再填 [0, 20] 内的整数，指定每个输出位置返回的候选 token 数。需确认模型支持。",
        (1441, 1443, 1447, 1451, 1449),
    ),
    "parallel_tool_calls": Field(
        "true", "允许返回多个待调用工具时填 true，最多返回一个时填 false。", (1123, 1127, 1129)
    ),
    "prompt_cache_key": Field(
        MISSING,
        "连续上下文使用同一不可读的内部会话 ID，跨用户或并行会话用不同值。省略不会关闭隐式缓存。",
        (1147, 1151, 1153, 1157),
    ),
    "reasoning_effort": Field(
        "本页未列，需查深度思考文档",
        "按模型支持情况设置思考深度，如 low、medium 或 high。",
        (1161, 1169, 1171, 1173, 1183),
    ),
    "thinking": Field(
        MODEL,
        "用对象内的 type 控制思考，enabled 开启，disabled 关闭。先确认模型支持。",
        (1327, 1333, 1337, 1341, 1343),
    ),
    "thinking.type": Field(
        MODEL,
        "先确认模型支持，填 enabled 开启思考，填 disabled 关闭。",
        (1335, 1337, 1333, 1341, 1343),
    ),
    "response_format": Field(
        '{"type": "text"}',
        "传对象，type 可填 text、json_schema 或 json_object。使用前确认模型支持。",
        (1185, 1187, 1191, 1231, 1233),
    ),
    "response_format.type": Field(
        "text（沿用 response_format 默认对象）",
        "可填 text、json_schema 或 json_object。",
        (1229, 1231, 1233, 1185, 1187),
    ),
    "response_format.json_schema": Field(
        MISSING,
        "用对象提供 JSON 结构，填写 name 和 schema。",
        (1195, 1197, 1199, 1201, 1203, 1207, 1209),
    ),
    "response_format.json_schema.strict": Field(
        "false",
        "设为 true 时严格遵循 schema 中定义的格式，false 时尽可能遵循。",
        (1219, 1221, 1225, 1227),
    ),
    "response_format.json_schema.name": Field(
        REQUIRED, "给本次响应格式填写 JSON Schema 名称。", (1201, 1203, 1205)
    ),
    "response_format.json_schema.schema": Field(
        REQUIRED, "用对象填写回答格式的 JSON Schema 定义。", (1207, 1209, 1211)
    ),
    "response_format.json_schema.description": Field(
        MISSING, "说明回答用途，便于模型按指定格式生成。", (1213, 1215, 1217)
    ),
    "service_tier": Field(
        "沿用已配置的推理模式，未配置则为 default",
        "填 default 使用常规模式，fast 优先使用低延迟模式，flex 使用低优模式。",
        (1235, 1239, 1241, 1245, 1251),
    ),
    "stop": Field(
        "null",
        "传字符串或字符串数组。命中停止词后停止生成，不输出停止词本身。通常最多 4 个，部分模型上限和思考模式限制不同。",
        (1253, 1255, 1257, 1259, 1261, 1263, 1267, 1269),
    ),
    "stream": Field(
        "false", "设为 true 时通过 SSE 逐块输出，设为 false 时一次性返回。", (1273, 1277, 1279)
    ),
    "stream_options": Field(
        "null",
        "开启 stream 后设置此对象，例如用 include_usage 控制结束前的用量信息。部分型号不支持该控制项。",
        (1281, 1283, 1297, 1299, 1307),
    ),
    "stream_options.chunk_include_usage": Field(
        "false",
        "开启 stream 后将此项设为 true，可在每个块的 usage 中返回截至该块的累计 token 用量。",
        (1285, 1287, 1283, 1289, 1291),
    ),
    "stream_options.include_usage": Field(
        "false",
        "开启 stream 后将此项设为 true，可在结束前额外返回一个含总用量的块。部分型号不支持此控制项，详见引文。",
        (1295, 1297, 1283, 1301, 1307),
    ),
    "tool_choice": Field(
        "提供工具时为 auto，未提供时为 none",
        "填 required 要求调用至少一个工具，或传对象指定工具。",
        (1345, 1349, 1351, 1353, 1355),
    ),
    "tool_choice.function.name": Field(
        REQUIRED, "指定工具时填写要调用的函数名。", (1379, 1381, 1383, 1355)
    ),
    "tool_choice.type": Field(REQUIRED, "指定函数时填 function。", (1385, 1387, 1389)),
    "tools": Field(
        "null",
        "传工具对象数组。函数工具的 type 填 function，function 中声明 name 等信息。",
        (1391, 1395, 1397, 1399, 1403, 1405, 1437, 1439),
    ),
    "tools.type": Field(REQUIRED, "函数工具填 function。", (1435, 1437, 1439)),
    "tools.function": Field(
        REQUIRED, "填写工具信息对象，包括必填的 name。", (1397, 1399, 1401, 1403, 1405)
    ),
    "tools.function.name": Field(REQUIRED, "填写函数名供模型识别与调用。", (1403, 1405, 1407)),
    "tools.function.description": Field(
        MISSING, "用字符串描述函数，帮助模型判断是否调用。", (1409, 1411, 1413)
    ),
    "tools.function.parameters": Field(
        MISSING, "用 JSON Schema 对象描述函数参数，字段名区分大小写。", (1415, 1417, 1419, 1427)
    ),
    "tools.function.strict": Field(
        MISSING,
        "先确认模型与接口支持，再设为 true。把每层的所有属性列入 required，并为对象设 additionalProperties 为 false。",
        (1145, 1149, 1151, 1153),
        FLOW,
    ),
    "web_search_options": Field(
        "省略时忽略该项",
        "传空对象 {} 或含子参数的对象触发搜索准入判定，模型自行决定是否搜索。同时传 tools 时联网搜索不生效。",
        (1481, 1485, 1489, 1491, 1493),
    ),
    "web_search_options.search_context_size": Field(
        MISSING, "可选 low、medium、high，但本版文档明确该参数不生效。", (1495, 1497, 1499)
    ),
    "web_search_options.user_location": Field(
        MISSING, "文档标注该对象不生效。", (1501, 1503, 1505)
    ),
    "messages.content.video_url.fps": Field(
        "1.0",
        "视频抽帧频率可填 [0.2, 5] 内的数。取值越低，token 花费越少。",
        (471, 473, 475, 479, 481),
    ),
    "messages.content.image_url.detail": Field(
        MODEL, "图片解析粒度可选 low、high、xhigh。", (377, 379, 383)
    ),
    "messages.content.image_url.image_pixel_limit": Field(
        "null",
        "用对象指定图片像素范围，优先于 detail。省略时按 detail 取对应的像素上下限。",
        (397, 399, 401, 403, 405),
    ),
    "messages.content.image_url.image_pixel_limit.max_pixels": Field(
        "按 detail 对应的 max_pixels 取值", "填写整数，最大值 9031680。", (411, 413, 415, 417)
    ),
    "messages.content.image_url.image_pixel_limit.min_pixels": Field(
        "按 detail 对应的 min_pixels 取值", "填写整数，最小值 1764。", (419, 421, 423, 425)
    ),
    "messages.content.input_audio.format": Field(
        MISSING, "使用 data 时必填音频 MIME 类型，如 mp3 填 audio/mpeg。", (529, 531, 533, 535)
    ),
    "messages.content.file.filename": Field(
        MISSING, "使用 file_data 时必填文件名。", (609, 611, 613)
    ),
    "messages.content.file.file_data": Field(
        MISSING,
        "填文件内容的 Base64 编码，单文件不超过 50 MB，同时填写 filename。",
        (585, 587, 589, 611, 613),
    ),
    "messages.content.file.file_url": Field(
        MISSING, "填可访问的文件 URL，单文件不超过 50 MB。", (603, 605, 607)
    ),
    "X-Ark-Max-Wait-Timeout-Ms": Field(
        "文档未注明，300000 是示例值",
        "在请求 header 中填写突发请求最大排队时间，单位毫秒，建议 60000 至 600000。",
        (110, 108),
        BURST,
    ),
    "Authorization": Field(
        MISSING, "在数据面 API 的请求头中使用 Bearer $ARK_API_KEY。", (37, 40), AUTH
    ),
    "previous_response_id": Field(
        MISSING,
        "按 Responses API 的示例填前一次响应的 ID，用于管理上下文。",
        (190, 183, 195),
        "text-generation",
    ),
    "call_id": Field(
        MISSING,
        "Responses API 回填时在 input 的 function_call_output 中用 call_id 关联调用，将结果放入 output。",
        (25,),
        FLOW,
    ),
    "tool_use_id": Field(
        MISSING,
        "Messages API 回填时在 user 消息的 tool_result 中用 tool_use_id 关联调用的 id。",
        (26,),
        FLOW,
    ),
}
for medium, line in {"image_url": 385, "video_url": 459, "input_audio": 517, "file": 591}.items():
    FIELDS[f"messages.content.{medium}.file_id"] = Field(
        MISSING,
        "填写 Files API 返回的文件 ID，状态需为 active，文件类型须匹配，且与 API Key 属于同一项目。",
        (line, line + 2, line + 6, line + 8, line + 10),
    )
