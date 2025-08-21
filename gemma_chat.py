#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Gemma-3-12B-IT GGUF Model Chat Interface
LM Studio benzeri basit komut satırı arayüzü
"""

import os
import sys
import psutil
import base64
from io import BytesIO
from PIL import Image
from llama_cpp import Llama
from llama_cpp.llama_chat_format import Llava15ChatHandler

def set_high_priority():
    """İşlem önceliğini yükselt (LM Studio benzeri performans)"""
    try:
        # Windows için işlem önceliğini yükselt
        if os.name == 'nt':  # Windows
            import subprocess
            subprocess.run(['wmic', 'process', 'where', f'processid={os.getpid()}', 'CALL', 'setpriority', '32768'], 
                         capture_output=True, shell=True)
        else:  # Linux/Mac
            os.nice(-10)  # Negatif = yüksek öncelik
        print("✅ CPU önceliği yükseltildi (LM Studio benzeri)")
    except Exception as e:
        print(f"⚠️  CPU önceliği ayarlanamadı: {e}")

def load_model():
    """Gemma modelini yükler (LM Studio benzeri Vision desteği)"""
    model_path = "gemma-3-12b-it-GGUF/gemma-3-12b-it-Q4_K_M.gguf"
    mmproj_path = "gemma-3-12b-it-GGUF/mmproj-model-f16.gguf"
    
    if not os.path.exists(model_path):
        print(f"❌ Model dosyası bulunamadı: {model_path}")
        print("Lütfen model dosyasının doğru konumda olduğundan emin olun.")
        return None
    
    if not os.path.exists(mmproj_path):
        print(f"⚠️  Vision model dosyası bulunamadı: {mmproj_path}")
        print("Sadece metin modunda çalışacak.")
        mmproj_path = None
    
    print("🔄 Model yükleniyor (LM Studio benzeri Vision)...")
    try:
        # CPU çekirdek sayısını al ve optimize et (LM Studio benzeri)
        cpu_cores = os.cpu_count()
        optimal_threads = min(cpu_cores, 8)  # Maksimum 8 thread (LM Studio limitli)
        
        print(f"🔧 CPU optimizasyonu: {optimal_threads} thread kullanılacak")
        
        # Vision chat handler ile model yükle (hız optimizasyonu)
        if mmproj_path:
            print("🔧 Vision chat handler oluşturuluyor...")
            try:
                chat_handler = Llava15ChatHandler(clip_model_path=mmproj_path, verbose=False)
                print("✅ Vision chat handler oluşturuldu")
                
                llm = Llama(
                    model_path=model_path,
                    chat_handler=chat_handler,
                    n_ctx=1024,         # Küçült (LM Studio benzeri)
                    n_threads=optimal_threads,  
                    n_batch=1024,       # Büyült (daha hızlı)
                    verbose=False,      
                    use_mlock=False,    
                    use_mmap=True,
                    n_gpu_layers=0,     # CPU-only
                    rope_scaling_type=0, # Hız için
                    rope_freq_base=0,   # Default değer
                )
                vision_enabled = True
            except Exception as e:
                print(f"⚠️ Vision handler başarısız: {e}")
                print("🔄 Vision olmadan yükleniyor...")
                # Vision olmadan yükle
                llm = Llama(
                    model_path=model_path,
                    n_ctx=1024,
                    n_threads=optimal_threads,
                    n_batch=1024,
                    verbose=False,
                    use_mlock=False,
                    use_mmap=True,
                )
                vision_enabled = False
        else:
            # Vision olmadan yükle
            llm = Llama(
                model_path=model_path,
                n_ctx=1024,
                n_threads=optimal_threads,
                n_batch=1024,
                verbose=False,
                use_mlock=False,
                use_mmap=True,
            )
            vision_enabled = False
        print("✅ Model başarıyla yüklendi! (Vision desteği aktif)")
        print(f"ℹ️  CPU Çekirdek Sayısı: {cpu_cores}")
        print(f"ℹ️  Kullanılan Thread Sayısı: {optimal_threads}")
        print(f"ℹ️  Bağlam Boyutu: 4096 token")
        print(f"ℹ️  Resim analizi desteği: {'✅' if vision_enabled else '❌'}")
        return llm
    except Exception as e:
        print(f"❌ Model yüklenirken hata: {e}")
        return None

def encode_image_to_base64(image_path):
    """Resmi base64 formatına çevirir - hız optimizasyonu"""
    try:
        with Image.open(image_path) as img:
            # Resmi LM Studio benzeri optimize et (daha küçük boyut = daha hızlı)
            if img.width > 512 or img.height > 512:
                img.thumbnail((512, 512), Image.Resampling.LANCZOS)  # Küçült
            
            # RGB formatına çevir
            if img.mode != 'RGB':
                img = img.convert('RGB')
            
            # Base64'e çevir (düşük kalite = daha hızlı)
            buffer = BytesIO()
            img.save(buffer, format='JPEG', quality=70, optimize=True)  # Kaliteyi düşür
            img_bytes = buffer.getvalue()
            img_base64 = base64.b64encode(img_bytes).decode('utf-8')
            
            return img_base64
    except Exception as e:
        print(f"❌ Resim yüklenirken hata: {e}")
        return None

def is_image_file(file_path):
    """Dosyanın resim dosyası olup olmadığını kontrol eder"""
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.gif', '.tiff', '.webp'}
    return os.path.splitext(file_path.lower())[1] in image_extensions

def process_image_query(llm, image_path, question="Bu resimde ne yazıyor? Resimde gördüğün tüm metinleri aynen yaz."):
    """Resim analizi yapar - Gemma için optimize edilmiş"""
    try:
        print(f"🔍 Resim dosyası kontrol ediliyor: {image_path}")
        
        # Dosya varlığını kontrol et
        if not os.path.exists(image_path):
            print(f"❌ Dosya bulunamadı: {image_path}")
            return None
            
        print(f"✅ Dosya bulundu: {os.path.basename(image_path)}")
        
        # Resmi base64'e çevir
        print("🖼️ Resim işleniyor...")
        img_base64 = encode_image_to_base64(image_path)
        if not img_base64:
            return None
        
        print("📤 Modele gönderiliyor...")
        print(f"🔧 Debug: Base64 uzunluğu: {len(img_base64)} karakter")
        
        # Vision özelliği için LM Studio uyumlu format
        try:
            print("🔄 Method 1: OpenAI format deneniyor...")
            # Method 1: OpenAI-style vision API (LM Studio'nun kullandığı format)
            messages = [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": question
                        },
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/jpeg;base64,{img_base64}",
                                "detail": "high"
                            }
                        }
                    ]
                }
            ]
            
            response = llm.create_chat_completion(
                messages=messages,
                max_tokens=256,      # Küçült (daha hızlı)
                temperature=0.0,     
                top_p=1.0,
                stream=False,
                top_k=40,           # Hız için ekle
                repeat_penalty=1.0, # Hız için ekle
            )
            
            result = response['choices'][0]['message']['content'].strip()
            print("✅ Method 1 başarılı: Resim analizi tamamlandı!")
            return result
            
        except Exception as e:
            print(f"⚠️ OpenAI format hatası: {e}")
            print("🔄 LLaVA format deneniyor...")
            
            # Method 2: LLaVA format (Gemma için daha uygun olabilir)
            try:
                # Resim yolunu doğrudan kullan
                messages = [
                    {
                        "role": "user", 
                        "content": f"<image>{image_path}</image>\n\n{question}\n\nSadece resimde gördüğün metinleri yaz, başka yorum yapma."
                    }
                ]
                
                response = llm.create_chat_completion(
                    messages=messages,
                    max_tokens=1024,
                    temperature=0.0
                )
                
                result = response['choices'][0]['message']['content'].strip()
                print("✅ LLaVA formatıyla analiz tamamlandı!")
                return result
                
            except Exception as e2:
                print(f"⚠️ LLaVA format hatası: {e2}")
                print("🔄 Son yöntem deneniyor...")
                
                # Method 3: Direkt llama() fonksiyonu ile resim
                try:
                    # Basit prompt + resim dosyası
                    response = llm(
                        f"<image>\nUser: {question}\nAssistant:",
                        max_tokens=1024,
                        temperature=0.0,
                        stop=["User:", "user:", "\n\n"],
                        images=[image_path]  # Dosya yolu direkt
                    )
                    
                    result = response['choices'][0]['text'].strip()
                    print("✅ Direkt yöntemle analiz tamamlandı!")
                    return result
                    
                except Exception as e3:
                    print(f"❌ Tüm yöntemler başarısız: {e3}")
                    return "❌ Bu model resim analizi yapamıyor. Vision desteği çalışmıyor."
            
            # Fallback: Basit prompt yöntemi
            try:
                # LLaVA tarzı basit format
                prompt = f"""USER: <image>
{question}

Lütfen bu resmi analiz et ve içindeki metinleri aynen yaz. Eğer Türkçe metin varsa, Türkçe karakterleri doğru şekilde göster.

ASSISTANT:"""

                response = llm(
                    prompt,
                    max_tokens=512,
                    temperature=0.1,
                    stop=["USER:", "\nUSER:", "Human:", "\nHuman:"],
                    images=[img_base64]  # Base64 resim
                )
                
                result = response['choices'][0]['text'].strip()
                print("✅ Alternatif yöntemle analiz tamamlandı!")
                return result
                
            except Exception as e2:
                print(f"❌ Alternatif yöntem de başarısız: {e2}")
                return "❌ Resim analiz edilemedi. Model bu resmi işleyemiyor olabilir."
        
    except Exception as e:
        print(f"❌ Genel hata: {e}")
        return None

def chat_with_model(llm):
    """Model ile sohbet etme fonksiyonu (Vision desteği ile)"""
    print("\n" + "="*60)
    print("🤖 Gemma-3-12B-IT ile Sohbet (Vision Desteği)")
    print("="*60)
    print("• Çıkmak için 'quit', 'exit' veya 'çık' yazın")
    print("• Geçmişi temizlemek için 'clear' yazın")
    print("• Resim analizi için: 'resim dosya_yolu' veya sadece dosya yolu yazın")
    print("• Örnek: 'resim C:\\Users\\Desktop\\foto.jpg'")
    print("• Örnek: 'C:\\Users\\Desktop\\foto.jpg ne yazıyor?'")
    print("="*60 + "\n")
    
    conversation_history = []
    
    while True:
        try:
            # Kullanıcı girişi al
            user_input = input("👤 Siz: ").strip()
            
            # Çıkış komutları
            if user_input.lower() in ['quit', 'exit', 'çık', 'q']:
                print("👋 Hoşçakalın!")
                break
            
            # Geçmişi temizleme
            if user_input.lower() in ['clear', 'temizle']:
                conversation_history = []
                print("🧹 Sohbet geçmişi temizlendi.\n")
                continue
            
            # Boş giriş kontrolü
            if not user_input:
                continue
            
            # Resim analizi kontrolü
            image_processed = False
            
            # "resim" komutu kontrolü
            if user_input.lower().startswith('resim '):
                image_path = user_input[6:].strip().strip('"').strip("'")
                if os.path.exists(image_path) and is_image_file(image_path):
                    print("🖼️  Resim analiz ediliyor...")
                    result = process_image_query(llm, image_path)
                    if result:
                        print(f"🤖 Gemma: {result}\n")
                    else:
                        print("❌ Resim analiz edilemedi.\n")
                    image_processed = True
                else:
                    print(f"❌ Resim dosyası bulunamadı: {image_path}\n")
                    continue
            
            # Dosya yolu kontrolü (resim dosyası var mı?)
            elif not image_processed:
                # Girişte dosya yolu var mı kontrol et
                words = user_input.split()
                for word in words:
                    # Windows dosya yolu kontrolü
                    if ('\\' in word or '/' in word) and os.path.exists(word.strip('"').strip("'")):
                        clean_path = word.strip('"').strip("'")
                        if is_image_file(clean_path):
                            print("🖼️  Resim tespit edildi, analiz ediliyor...")
                            # Soruyu resim yolundan ayır
                            question = user_input.replace(word, "").strip()
                            if not question:
                                question = "Bu resimde ne yazıyor? Resimde gördüğün metni aynen yaz."
                            
                            result = process_image_query(llm, clean_path, question)
                            if result:
                                print(f"🤖 Gemma: {result}\n")
                            else:
                                print("❌ Resim analiz edilemedi.\n")
                            image_processed = True
                            break
            
            # Eğer resim işlenmediyse normal sohbet
            if not image_processed:
                # Sohbet geçmişini oluştur
                conversation_history.append(f"Human: {user_input}")
                
                # Messages formatında chat completion kullan
                messages = []
                for i, msg in enumerate(conversation_history):
                    if msg.startswith("Human: "):
                        messages.append({"role": "user", "content": msg[7:]})
                    elif msg.startswith("Assistant: "):
                        messages.append({"role": "assistant", "content": msg[11:]})
                
                print("🤖 Gemma: ", end="", flush=True)
                
                # Model yanıtını al
                response = llm.create_chat_completion(
                    messages=messages,
                    max_tokens=256,
                    temperature=0.7,
                    top_p=0.9,
                )
                
                # Yanıtı al ve göster
                reply = response['choices'][0]['message']['content'].strip()
                print(reply)
                
                # Yanıtı geçmişe ekle
                conversation_history.append(f"Assistant: {reply}")
                
                # Geçmiş çok uzunsa kısalt
                if len(conversation_history) > 10:
                    conversation_history = conversation_history[-8:]
                
                print()  # Boş satır
            
        except KeyboardInterrupt:
            print("\n\n👋 Ctrl+C ile çıkılıyor. Hoşçakalın!")
            break
        except Exception as e:
            print(f"\n❌ Hata oluştu: {e}")
            continue

def main():
    """Ana fonksiyon"""
    print("🚀 Gemma-3-12B-IT GGUF Model Başlatılıyor (Vision Desteği)...")
    
    # CPU önceliğini yükselt
    set_high_priority()
    
    # Modeli yükle
    llm = load_model()
    if llm is None:
        return
    
    # Sohbeti başlat
    chat_with_model(llm)

if __name__ == "__main__":
    main()
