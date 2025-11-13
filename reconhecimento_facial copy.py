import cv2
import face_recognition
import numpy as np

# Lista para armazenar os encodings (vetores numéricos) dos rostos conhecidos
known_face_encodings = []
# Lista para armazenar os nomes correspondentes
known_face_names = []

# Tenta carregar imagens de rostos conhecidos
try:
    # Carrega a imagem de Aisha
    aisha_image = face_recognition.load_image_file("aisha.jpg")
    # Extrai o encoding do rosto (assume que há pelo menos um rosto)
    aisha_encodings = face_recognition.face_encodings(aisha_image)
    if aisha_encodings:  # Verifica se encontrou um rosto
        aisha_encoding = aisha_encodings[0]
        known_face_encodings.append(aisha_encoding)
        known_face_names.append("Aisha Bitler")
        print("Rosto de Aisha carregado com sucesso!")
    else:
        print("Nenhum rosto detectado em aisha.jpg. Verifique a imagem.")
    
    # Adicione mais pessoas aqui (descomente e edite)
    # Exemplo para Biden:
    # biden_image = face_recognition.load_image_file("biden.jpg")
    # biden_encodings = face_recognition.face_encodings(biden_image)
    # if biden_encodings:
    #     biden_encoding = biden_encodings[0]
    #     known_face_encodings.append(biden_encoding)
    #     known_face_names.append("Joe Biden")
    #     print("Rosto de Joe Biden carregado!")
    # else:
    #     print("Nenhum rosto detectado em biden.jpg.")

except FileNotFoundError:
    print("Erro: Arquivo de imagem não encontrado. Coloque 'aisha.jpg' na mesma pasta do código.")
except Exception as e:
    print(f"Erro ao carregar imagens: {e}")

# Verifica se há pelo menos um rosto conhecido carregado
if not known_face_encodings:
    print("Nenhum rosto conhecido carregado. Adicione imagens válidas e execute novamente.")
    exit()

# Inicializa a captura de vídeo da webcam (0 = câmera padrão)
video_capture = cv2.VideoCapture(0)

# Verifica se a câmera abriu
if not video_capture.isOpened():
    print("Erro: Não foi possível acessar a webcam.")
    exit()

print("Iniciando reconhecimento facial. Pressione 'q' para sair.")

while True:
    # Captura um frame da webcam
    ret, frame = video_capture.read()
    if not ret:
        print("Erro ao capturar frame da câmera.")
        break
    
    # Converte o frame para RGB (necessário para face_recognition)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    # Detecta as localizações dos rostos no frame
    face_locations = face_recognition.face_locations(rgb_frame)
    # Extrai os encodings dos rostos detectados
    face_encodings = face_recognition.face_encodings(rgb_frame, face_locations)
    
    # Para cada rosto detectado, compara com os conhecidos
    for (top, right, bottom, left), face_encoding in zip(face_locations, face_encodings):
        # Compara o encoding atual com os conhecidos
        matches = face_recognition.compare_faces(known_face_encodings, face_encoding)
        name = "Desconhecido"
        
        # Calcula as distâncias para encontrar o melhor match
        face_distances = face_recognition.face_distance(known_face_encodings, face_encoding)
        best_match_index = np.argmin(face_distances)
        
        # Se houver um match (distância pequena), atribui o nome
        if matches[best_match_index]:
            name = known_face_names[best_match_index]
        
        # Desenha um retângulo verde ao redor do rosto
        cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
        # Escreve o nome acima do retângulo
        cv2.putText(frame, name, (left, top - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
    
    # Exibe o frame na janela
    cv2.imshow('Reconhecimento Facial Avançado', frame)
    
    # Sai do loop se pressionar 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Libera a câmera e fecha as janelas
video_capture.release()
cv2.destroyAllWindows()
print("Reconhecimento facial encerrado.")
