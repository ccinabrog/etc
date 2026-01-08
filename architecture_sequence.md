# 애플리케이션 시퀀스 다이어그램

## 전체 처리 흐름

```mermaid
sequenceDiagram
    participant Main as main.py<br/>(main 함수)
    participant CUDA as cuda_context<br/>(CUDA 관리)
    participant Converter as model_converter<br/>(엔진 준비)
    participant Reader as video/reader<br/>(비디오 I/O)
    participant AsyncProc as AsyncVideoProcessor<br/>(비동기 파이프라인)
    participant FrameWorker as frame_reader_worker<br/>(스레드 1)
    participant InferWorker as inference_worker<br/>(스레드 2)
    participant GPU as GPU/CUDA<br/>(하드웨어)

    Note over Main: 프로그램 시작

    %% 초기화 단계
    Main->>CUDA: initialize_tensorrt_first()
    activate CUDA
    CUDA->>CUDA: is_jetson() 체크
    CUDA->>GPU: init_cuda_primary_context()
    GPU-->>CUDA: Primary Context 생성 완료
    CUDA->>CUDA: register_cleanup_handlers()
    CUDA-->>Main: 초기화 완료
    deactivate CUDA

    %% 엔진 준비 단계
    Main->>Converter: prepare_inference_engine(model_path)
    activate Converter
    Converter->>Converter: VivitImageProcessor.from_pretrained()
    Converter->>Converter: VivitForVideoClassification.from_pretrained()
    
    alt TensorRT 사용 가능
        Converter->>Converter: convert_to_onnx(model)
        Converter->>Converter: convert_to_tensorrt(onnx_path)
        Converter->>GPU: TensorRT 엔진 로드
        GPU-->>Converter: TRT 엔진 준비 완료
        Converter-->>Main: ("tensorrt", trt_model, processor)
    else ONNX 사용
        Converter->>Converter: convert_to_onnx(model)
        Converter->>Converter: create_onnx_session(onnx_path)
        Converter-->>Main: ("onnx", session, processor)
    else PyTorch 폴백
        Converter-->>Main: ("pytorch", model, processor)
    end
    deactivate Converter

    %% 비디오 열기
    Main->>Reader: open_video_with_gpu_acceleration(video_path)
    activate Reader
    loop GPU 가속 옵션 시도
        Reader->>GPU: av.open(video_path, options)
        alt 성공
            GPU-->>Reader: GPU 가속 활성화
        else 실패
            Note over Reader,GPU: 다음 옵션 시도
        end
    end
    alt 모든 GPU 옵션 실패
        Reader->>Reader: CPU fallback
    end
    Reader-->>Main: (container, gpu_accelerated)
    deactivate Reader

    %% 세그먼트 수 계산
    Main->>Main: 세그먼트 수 계산<br/>(total_frames - 256) // 32 + 1

    %% 비동기 처리 시작
    Main->>AsyncProc: AsyncVideoProcessor(container, processor, model, engine_type)
    activate AsyncProc
    AsyncProc->>AsyncProc: frame_queue 생성<br/>result_queue 생성<br/>stop_event 생성
    AsyncProc-->>Main: processor 인스턴스 생성 완료

    %% 스레드 시작
    Main->>AsyncProc: process(num_segments, fps, class_names)
    activate AsyncProc
    AsyncProc->>FrameWorker: threading.Thread(frame_reader_worker_streaming)
    AsyncProc->>InferWorker: threading.Thread(inference_worker)
    
    par 프레임 읽기 스레드
        activate FrameWorker
        FrameWorker->>FrameWorker: StreamingVideoReader 초기화<br/>(256프레임 링 버퍼)
        loop 각 프레임 처리
            FrameWorker->>Reader: iter_frames()
            Reader->>GPU: 비디오 디코딩 (GPU 가속)
            GPU-->>Reader: 프레임 데이터
            Reader-->>FrameWorker: 프레임 반환
            FrameWorker->>FrameWorker: buf.append(frame)
            
            alt 256프레임 이상 & 32프레임 간격
                FrameWorker->>FrameWorker: sample_segment_from_buffer()<br/>(32프레임 샘플링)
                FrameWorker->>AsyncProc: frame_queue.put(segment)
                Note over FrameWorker,AsyncProc: 세그먼트 메타데이터:<br/>segment_id, frames, video array
            end
            
            alt num_segments 도달
                FrameWorker->>AsyncProc: frame_queue.put(None)
            end
        end
        deactivate FrameWorker
    and 추론 스레드
        activate InferWorker
        InferWorker->>CUDA: g_cuda_ctx.push()
        CUDA-->>InferWorker: CUDA 컨텍스트 활성화
        
        loop 세그먼트 처리
            InferWorker->>AsyncProc: frame_queue.get()
            
            alt 세그먼트 받음
                AsyncProc-->>InferWorker: segment_data
            
                InferWorker->>InferWorker: _prepare_batch_inputs()<br/>(VivitImageProcessor)
                InferWorker->>GPU: 전처리 (프레임 정규화)
                GPU-->>InferWorker: 전처리된 텐서<br/>(B,T,3,224,224)
                
                InferWorker->>InferWorker: run_inference()<br/>(engine_type별 분기)
                
                alt TensorRT
                    InferWorker->>GPU: TensorRT 추론
                    GPU-->>InferWorker: logits
                else ONNX
                    InferWorker->>GPU: ONNX Runtime 추론
                    GPU-->>InferWorker: logits
                else PyTorch
                    InferWorker->>GPU: PyTorch 추론
                    GPU-->>InferWorker: logits
                end
                
                InferWorker->>InferWorker: softmax + argmax<br/>클래스 예측
                InferWorker->>AsyncProc: result_queue.put(result)
                Note over InferWorker,AsyncProc: 결과:<br/>segment, class_name,<br/>confidence, time_range
            else 종료 신호 (None)
                Note over InferWorker: 루프 종료
            end
        end
        
        InferWorker->>CUDA: g_cuda_ctx.pop()
        CUDA-->>InferWorker: 컨텍스트 해제
        deactivate InferWorker
    and 메인 스레드 (결과 수집)
        loop num_segments까지
            Main->>AsyncProc: result_queue.get(timeout=10)
            AsyncProc-->>Main: result
            Main->>Main: 결과 출력<br/>format_time() + 클래스 + 신뢰도
            Main->>Main: results.append(result)
        end
    end

    %% 정리
    Main->>AsyncProc: stop_event.set()
    Main->>FrameWorker: t_reader.join(timeout=5)
    Main->>InferWorker: t_infer.join(timeout=5)
    
    AsyncProc->>AsyncProc: results.sort(key=segment)
    AsyncProc-->>Main: 정렬된 results 반환
    deactivate AsyncProc

    %% 후처리 및 집계
    Main->>Main: analyze_specific_time_ranges()<br/>(time_ranges.txt 지원)
    Main->>Main: 클래스별 통계 계산
    Main->>Main: 결과 파일 저장<br/>(mp4_analysis_*.txt)
    
    %% 정리
    Main->>Reader: container.close()
    Main->>CUDA: cleanup_cuda_context(force=True)
    activate CUDA
    CUDA->>GPU: CUDA 컨텍스트 정리
    GPU-->>CUDA: 정리 완료
    CUDA-->>Main: 정리 완료
    deactivate CUDA

    Note over Main: 프로그램 종료
```

## 세부 시퀀스: 엔진 준비 단계

```mermaid
sequenceDiagram
    participant Main as main.py
    participant Converter as model_converter
    participant TRT as trt_engine
    participant ONNX as ONNX Runtime
    participant PyTorch as PyTorch Model
    participant Disk as 디스크

    Main->>Converter: prepare_inference_engine(model_path)

    %% 프로세서 로드
    Converter->>Disk: VivitImageProcessor.from_pretrained()
    Disk-->>Converter: processor

    %% 모델 로드
    Converter->>Disk: VivitForVideoClassification.from_pretrained()
    Disk-->>Converter: pytorch_model

    %% TensorRT 경로
    alt engine_choice == "tensorrt"
        Converter->>Disk: model.onnx 존재 확인
        alt ONNX 없음
            Converter->>Converter: convert_to_onnx(pytorch_model)
            Converter->>PyTorch: torch.onnx.export()
            PyTorch-->>Converter: onnx_model
            Converter->>Disk: model.onnx 저장
        end
        
        Converter->>Disk: model.trt 존재 확인
        alt TRT 없음
            Converter->>TRT: convert_to_tensorrt(onnx_path)
            activate TRT
            TRT->>TRT: TensorRT 빌더 생성
            TRT->>TRT: ONNX 파서로 네트워크 생성
            TRT->>TRT: 최적화 프로파일 설정
            TRT->>Disk: model.trt 저장
            deactivate TRT
        end
        
        Converter->>TRT: load_tensorrt_engine(trt_path)
        activate TRT
        TRT->>Disk: model.trt 로드
        TRT->>TRT: ExecutionContext 생성
        TRT-->>Converter: trt_model (engine, context)
        deactivate TRT
        
        Converter-->>Main: ("tensorrt", trt_model, processor)
    end

    %% ONNX 경로
    alt engine_choice == "onnx" or TensorRT 실패
        Converter->>Disk: model.onnx 존재 확인
        alt ONNX 없음
            Converter->>Converter: convert_to_onnx(pytorch_model)
            Converter->>PyTorch: torch.onnx.export()
            PyTorch-->>Converter: onnx_model
            Converter->>Disk: model.onnx 저장
        end
        
        Converter->>ONNX: create_onnx_session(onnx_path)
        activate ONNX
        ONNX->>ONNX: SessionOptions 설정
        ONNX->>ONNX: CUDAExecutionProvider 설정
        ONNX->>Disk: model.onnx 로드
        ONNX-->>Converter: inference_session
        deactivate ONNX
        
        Converter-->>Main: ("onnx", session, processor)
    end

    %% PyTorch 폴백
    alt 모든 엔진 실패
        Converter->>PyTorch: model.half() (FP16)
        Converter->>PyTorch: model.eval()
        Converter-->>Main: ("pytorch", model, processor)
    end
```

## 세부 시퀀스: 비동기 추론 워커

```mermaid
sequenceDiagram
    participant FrameWorker as frame_reader_worker
    participant Queue as frame_queue
    participant InferWorker as inference_worker
    participant Processor as VivitImageProcessor
    participant Engine as 추론 엔진<br/>(TRT/ONNX/PyTorch)
    participant ResultQueue as result_queue

    Note over FrameWorker: 스레드 시작
    
    loop 비디오 프레임 순회
        FrameWorker->>FrameWorker: frame = next(iter_frames())
        FrameWorker->>FrameWorker: buf.append(frame)<br/>(링 버퍼, maxlen=256)
        
        alt frames_seen >= 256 && offset % 32 == 0
            FrameWorker->>FrameWorker: sample_segment_from_buffer()<br/>최근 256프레임에서<br/>8프레임 간격으로 32개 샘플링
            FrameWorker->>Queue: put({segment_id, video, frames})
            Note over Queue: 세그먼트 데이터 전달
        end
    end
    
    FrameWorker->>Queue: put(None)<br/>(종료 신호)

    Note over InferWorker: 스레드 시작 (병렬 실행)
    InferWorker->>InferWorker: g_cuda_ctx.push()
    
    loop 세그먼트 처리
        InferWorker->>Queue: get()<br/>(블로킹 대기)
        
        alt segment_data != None
            Queue-->>InferWorker: segment_data
            
            InferWorker->>InferWorker: batch = [segment_data["video"]]
            InferWorker->>Processor: _prepare_batch_inputs(batch)
            activate Processor
            Processor->>Processor: videos를 리스트로 변환<br/>프레임을 uint8로 변환
            Processor->>Processor: processor(videos)<br/>정규화 + 텐서 변환
            Processor-->>InferWorker: inputs (pixel_values)<br/>(B,T,3,224,224)
            deactivate Processor
            
            InferWorker->>Engine: run_inference(inputs)
            activate Engine
            
            alt TensorRT
                Engine->>Engine: ctx.set_tensor_address()
                Engine->>Engine: ctx.execute_async_v3()
                Engine->>Engine: memcpy_dtoh_async()
            else ONNX
                Engine->>Engine: session.run(None, inputs_np)
            else PyTorch
                Engine->>Engine: model(**inputs)
                Engine->>Engine: autocast() (FP16)
            end
            
            Engine-->>InferWorker: logits
            deactivate Engine
            
            InferWorker->>InferWorker: softmax(logits)
            InferWorker->>InferWorker: argmax() → predicted_class
            InferWorker->>InferWorker: confidence = probs[class]
            
            InferWorker->>InferWorker: result = {<br/>segment, class_name,<br/>confidence, time_range<br/>}
            InferWorker->>ResultQueue: put(result)
            
        else None (종료)
            Note over InferWorker: 루프 종료
        end
    end
    
    InferWorker->>InferWorker: g_cuda_ctx.pop()
```

## 데이터 구조 흐름

```mermaid
sequenceDiagram
    participant Video as 비디오 파일
    participant Decoder as GPU 디코더
    participant Buffer as 링 버퍼<br/>(256 프레임)
    participant Segment as 세그먼트<br/>(32 프레임)
    participant Preproc as 전처리
    participant Model as 모델 입력<br/>(B,32,3,224,224)
    participant Inference as 추론
    participant Output as 출력

    Video->>Decoder: MP4 파일 읽기
    Decoder->>Buffer: RGB 프레임 스트림<br/>(H×W×3)
    
    Note over Buffer: 최대 256프레임 유지<br/>(FIFO)
    
    Buffer->>Segment: 8프레임 간격 샘플링<br/>32개 프레임 추출<br/>(T=32, H, W, 3)
    
    Segment->>Preproc: numpy array<br/>(32, H, W, 3)
    Preproc->>Preproc: Resize (224×224)
    Preproc->>Preproc: Normalize
    Preproc->>Preproc: Stack to batch
    Preproc->>Model: torch.Tensor<br/>(1, 32, 3, 224, 224)
    
    Model->>Inference: pixel_values
    Inference->>Inference: ViViT Forward Pass
    Inference->>Output: logits (1, 3)
    
    Output->>Output: softmax → probabilities<br/>argmax → predicted_class<br/>confidence = max(probs)
    
    Note over Output: 결과:<br/>클래스: "정상"/"과다"/"부족"<br/>신뢰도: 0.0~1.0<br/>시간 범위: start~end
```
