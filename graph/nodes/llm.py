from graph.state import State
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage
from dotenv import load_dotenv
import os
import json
from typing import Any, Optional

def _extract_next_json(buffer: str) -> tuple[Optional[Any], str]:
    """
    Tìm JSON object đầu tiên trong buffer. Trả về (parsed_obj, remainder_buffer).
    Nếu chưa đủ, trả về (None, buffer).
    """
    start = buffer.find('{')
    if start == -1:
        return None, buffer

    depth = 0
    in_string = False
    escape = False
    for i in range(start, len(buffer)):
        ch = buffer[i]
        if in_string:
            if escape:
                escape = False
            elif ch == '\\':
                escape = True
            elif ch == '"':
                in_string = False
        else:
            if ch == '"':
                in_string = True
            elif ch == '{':
                depth += 1
            elif ch == '}':
                depth -= 1
                if depth == 0:
                    candidate = buffer[start:i+1]
                    try:
                        parsed = json.loads(candidate)
                        remainder = buffer[i+1:]
                        return parsed, remainder
                    except json.JSONDecodeError:
                        # chưa đủ hoặc payload không hợp lệ -> chờ thêm
                        return None, buffer
    return None, buffer

def stream_json_objects(llm, messages):
    """
    Generator: nhận chunk từ llm.stream_messages, cộng dồn vào buffer,
    yield mỗi khi tìm được 1 JSON object hoàn chỉnh.
    """
    buffer = ""
    for chunk in llm.stream(messages, stream_mode="update"):
        text = getattr(chunk, "content", chunk) if chunk is not None else ""
        if not isinstance(text, str):
            text = str(text)
        buffer += text

        while True:
            parsed, buffer = _extract_next_json(buffer)
            if parsed is None:
                break
            yield parsed

def call_llm(state: State):
    load_dotenv()
    api_key = os.getenv("api_key_gemini")

    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        temperature=0.4,
        max_tokens=None,
        timeout=None,
        max_retries=2,
        streaming=True,
        api_key=api_key
    )

    messages = [
        HumanMessage(content=f"""
                    Bạn là AI tạo quiz. Hãy trả về **JSON hợp lệ** theo TypeScript interface sau:

                    type QuizQuestion =
                      | ShortAnswerQuestion
                      | ParagraphQuestion
                      | MultipleChoiceQuestion
                      | CheckboxesQuestion
                      | DropdownQuestion;

                    Các loại question:

                    1. ShortAnswerQuestion
                    {{
                      id: string;
                      type: "short_answer";
                      question: string;
                      description?: string;
                      required?: boolean;
                      correctAnswer?: string;
                      config?: {{ placeholder?: string; minLength?: number; maxLength?: number; showCharCount?: boolean; pattern?: string }}
                    }}

                    2. ParagraphQuestion
                    {{
                      id: string;
                      type: "paragraph";
                      question: string;
                      description?: string;
                      required?: boolean;
                      correctAnswer?: string;
                      config?: {{ placeholder?: string; minLength?: number; maxLength?: number; minWords?: number; maxWords?: number; rows?: number; showCharCount?: boolean; showWordCount?: boolean; autoResize?: boolean }}
                    }}

                    3. MultipleChoiceQuestion
                    {{
                      id: string;
                      type: "multiple_choice";
                      question: string;
                      description?: string;
                      required?: boolean;
                      correctAnswer?: string;
                      config: {{ options: [{{id:string,label:string,value:string}}], layout?: "vertical"|"horizontal", allowOther?: boolean, otherValue?: string }}
                    }}

                    4. CheckboxesQuestion
                    {{
                      id: string;
                      type: "checkboxes";
                      question: string;
                      description?: string;
                      required?: boolean;
                      correctAnswer?: string[];
                      config: {{ options: [{{id:string,label:string,value:string}}], minSelections?: number, maxSelections?: number, allowOther?: boolean, otherValue?: string, showSelectAll?: boolean }}
                    }}

                    5. DropdownQuestion
                    {{
                      id: string;
                      type: "dropdown";
                      question: string;
                      description?: string;
                      required?: boolean;
                      correctAnswer?: string;
                      config: {{ options: [{{id:string,label:string,value:string}}], placeholder?: string }}
                    }}

                    **Yêu cầu:**
                    1. Tạo **3 questions**, bao gồm ít nhất 2 loại khác nhau.
                    2. `id` quiz/question/option là **chuỗi ngẫu nhiên**.
                    3. `question` và `description` phải liên quan đến chủ đề đã cho.
                    4. Điền optional field nếu hợp lý hoặc có thể bỏ qua.
                    5. `config.options` phải có ít nhất 2 lựa chọn nếu áp dụng.
                    6. Trả về lần lượt từng object JSON, không trả về cả quiz một lần.
                    7. Trả về **chỉ JSON**, không thêm bất kỳ văn bản hay comment nào.

                    Bài học:
                    {state['context']}
                    Câu hỏi:
                    {state['prompt']}
                                        """),
                    {
                        "role": "system",
                        "content": "Bạn chỉ trả về dữ liệu dạng json"
                    }
                            
                            ]

    for object in stream_json_objects(llm, messages):
      answer = object
      yield {'output': answer}


# if __name__ == "__main__":
#     test_state = {
#         'prompt': 'Tạo một bài quiz về các quốc gia châu Âu.',
#         'context': 'Các quốc gia châu Âu bao gồm Pháp, Đức, Ý, Tây Ban Nha, và nhiều quốc gia khác với lịch sử và văn hóa phong phú.'
#     }
#     for result in call_llm(test_state):
#         print(result)

# interface Quiz {{
                    #   id: string;
                    #   title: string;
                    #   description?: string;
                    #   questions: QuizQuestion[];
                    #   createdAt: string; // ISO date
                    #   updatedAt: string; // ISO date
                    # }}