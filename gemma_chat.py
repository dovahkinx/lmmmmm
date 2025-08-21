#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Gemma-3-12B-IT GGUF Model Chat Interface
LM Studio benzeri basit komut satırı arayüzü
"""

import os
import sys
import psutil
from llama_cpp import Llama

def set_low_priority():
    """İşlem önceliğini düşür (CPU kullanımını azalt)"""
    try:
        # Windows için işlem önceliğini düşür
        if os.name == 'nt':  # Windows
            import subprocess
            subprocess.run(['wmic', 'process', 'where', f'processid={os.getpid()}', 'CALL', 'setpriority', '16384'], 
                         capture_output=True, shell=True)
        else:  # Linux/Mac
            os.nice(10)
        print("✅ CPU önceliği düşürüldü")
    except Exception as e:
        print(f"⚠️  CPU önceliği ayarlanamadı: {e}")

def load_model():
    """Gemma modelini yükler"""
    model_path = "gemma-3-12b-it-GGUF/gemma-3-12b-it-Q4_K_M.gguf"
    
    if not os.path.exists(model_path):
        print(f"❌ Model dosyası bulunamadı: {model_path}")
        print("Lütfen model dosyasının doğru konumda olduğundan emin olun.")
        return None
    
    print("🔄 Model yükleniyor...")
    try:
        # CPU çekirdek sayısını al ve optimize et
        cpu_cores = os.cpu_count()
        optimal_threads = max(1, cpu_cores // 2)  # CPU'nun yarısını kullan
        
        llm = Llama(
            model_path=model_path,
            n_ctx=1024,         # Bağlam boyutunu küçült (bellek tasarrufu)
            n_threads=optimal_threads,  # CPU kullanımını sınırla
            n_batch=256,        # Batch boyutunu küçült
            verbose=False,      # Detaylı çıktıyı kapat
            use_mlock=False,    # Bellek kilitlemeyi kapat
            use_mmap=True,      # Memory mapping kullan (daha az RAM)
        )
        print("✅ Model başarıyla yüklendi!")
        print(f"ℹ️  CPU Çekirdek Sayısı: {cpu_cores}")
        print(f"ℹ️  Kullanılan Thread Sayısı: {optimal_threads}")
        print(f"ℹ️  Bağlam Boyutu: 1024 token")
        return llm
    except Exception as e:
        print(f"❌ Model yüklenirken hata: {e}")
        return None

def chat_with_model(llm):
    """Model ile sohbet etme fonksiyonu"""
    print("\n" + "="*50)
    print("🤖 Gemma-3-12B-IT ile Sohbet")
    print("="*50)
    print("• Çıkmak için 'quit', 'exit' veya 'çık' yazın")
    print("• Geçmişi temizlemek için 'clear' yazın")
    print("="*50 + "\n")
    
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
            
            # Sohbet geçmişini oluştur
            conversation_history.append(f"Human: {user_input}")
            
            # Prompt hazırla
            prompt = "\n".join(conversation_history) + "\nAssistant:"
            
            print("🤖 Gemma: ", end="", flush=True)
            
            # Model yanıtını al (optimize edilmiş ayarlar)
            response = llm(
                prompt,
                max_tokens=128,     # Token sayısını azalt (daha hızlı)
                temperature=0.7,    # Yaratıcılık seviyesi
                top_p=0.9,         # Nucleus sampling
                top_k=40,          # Top-k sampling ekle (performans artışı)
                repeat_penalty=1.1, # Tekrar cezası
                stop=["Human:", "human:", "User:", "user:"],  # Durma kelimeleri
                echo=False         # Prompt'u tekrarlama
            )
            
            # Yanıtı al ve göster
            reply = response['choices'][0]['text'].strip()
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
    print("🚀 Gemma-3-12B-IT GGUF Model Başlatılıyor...")
    
    # CPU önceliğini düşür
    set_low_priority()
    
    # Modeli yükle
    llm = load_model()
    if llm is None:
        return
    
    # Sohbeti başlat
    chat_with_model(llm)

if __name__ == "__main__":
    main()
