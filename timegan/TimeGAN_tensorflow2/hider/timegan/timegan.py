import tensorflow as tf
import numpy as np
import random
import matplotlib.pyplot as plt
from .modules.embedder import Embedder
from .modules.recovery import Recovery
from .modules.generator import Generator
from .modules.supervisor import Supervisor
from .modules.discriminator import Discriminator
from .modules.model_utils import extract_time, random_generator, batch_generator, save_dict_to_json
import logging, os, datetime, time

class TimeGAN(tf.keras.Model):
    def __init__(self, args):
        super().__init__()
        self.embedder = Embedder(args)
        self.recovery = Recovery(args)
        self.generator = Generator(args)
        self.supervisor = Supervisor(args)
        self.discriminator = Discriminator(args)
        self.mse = tf.keras.losses.MeanSquaredError()

    def recovery_forward(self, X, optimizer):
        with tf.GradientTape() as tape:
            H = self.embedder(X, training=True)
            X_tilde = self.recovery(H, training=True)
            E_loss_T0 = self.mse(X, X_tilde)
            E_loss0 = 10 * tf.math.sqrt(E_loss_T0)

        var_list = self.embedder.trainable_weights + self.recovery.trainable_weights
        grads = tape.gradient(E_loss0, var_list)
        grads, _ = tf.clip_by_global_norm(grads, 5.0)
        optimizer.apply_gradients(zip(grads, var_list))
        return E_loss_T0

    def supervisor_forward(self, X, Z, optimizer):
        with tf.GradientTape() as tape:
            H = self.embedder(X, training=True)
            H_hat_supervise = self.supervisor(H, training=True)
            G_loss_S = self.mse(H[:, 1:, :], H_hat_supervise[:, :-1, :])

        var_list = self.supervisor.trainable_weights
        grads = tape.gradient(G_loss_S, var_list)
        grads, _ = tf.clip_by_global_norm(grads, 5.0)
        optimizer.apply_gradients(zip(grads, var_list))
        return G_loss_S

    def generator_forward(self, X, Z, optimizer=None, gamma=1, v_weight=5.0, s_weight=100.0):
        with tf.GradientTape() as tape:
            H = self.embedder(X)
            E_hat = self.generator(Z, training=True)

            H_hat_supervise = self.supervisor(H, training=True)
            H_hat = self.supervisor(E_hat, training=True)
            X_hat = self.recovery(H_hat)

            H_noisy = H + tf.random.normal(tf.shape(H), stddev=0.05)
            H_hat_noisy = H_hat + tf.random.normal(tf.shape(H_hat), stddev=0.05)
            E_hat_noisy = E_hat + tf.random.normal(tf.shape(E_hat), stddev=0.05)

            Y_fake = self.discriminator(H_hat_noisy)
            Y_real = self.discriminator(H_noisy)
            Y_fake_e = self.discriminator(E_hat_noisy)

            G_loss_U = tf.math.reduce_mean(
                tf.keras.losses.binary_crossentropy(tf.ones_like(Y_fake), Y_fake, from_logits=True)
            )
            G_loss_U_e = tf.math.reduce_mean(
                tf.keras.losses.binary_crossentropy(tf.ones_like(Y_fake_e), Y_fake_e, from_logits=True)
            )
            G_loss_S = tf.math.reduce_mean(
                tf.keras.losses.mean_squared_error(H[:, 1:, :], H_hat_supervise[:, :-1, :])
            )

            G_loss_V1 = tf.math.reduce_mean(tf.math.abs(tf.math.sqrt(tf.nn.moments(X_hat, [0])[1] + 1e-6)
                                                        - tf.math.sqrt(tf.nn.moments(X, [0])[1] + 1e-6)))
            G_loss_V2 = tf.math.reduce_mean(tf.math.abs((tf.nn.moments(X_hat, [0])[0])
                                                        - (tf.nn.moments(X, [0])[0])))
            
            G_loss_V = G_loss_V1 + G_loss_V2
            
            G_loss = 1.0 * G_loss_U + gamma * G_loss_U_e + s_weight * tf.math.sqrt(G_loss_S) + v_weight * G_loss_V

        GS_var_list = self.generator.trainable_weights + self.supervisor.trainable_weights
        GS_grads = tape.gradient(G_loss, GS_var_list)
        GS_grads, _ = tf.clip_by_global_norm(GS_grads, 5.0)
        optimizer.apply_gradients(zip(GS_grads, GS_var_list))

        return G_loss_U, G_loss_S, G_loss_V

    def discriminator_forward(self, X, Z, optimizer=None, gamma=1, train_D=False):
        if train_D:
            with tf.GradientTape() as tape:
                H = self.embedder(X)
                E_hat = self.generator(Z)

                H_hat_supervise = self.supervisor(H)
                H_hat = self.supervisor(E_hat)
                
                H_noisy = H + tf.random.normal(tf.shape(H), stddev=0.05)
                H_hat_noisy = H_hat + tf.random.normal(tf.shape(H_hat), stddev=0.05)
                E_hat_noisy = E_hat + tf.random.normal(tf.shape(E_hat), stddev=0.05)

                Y_fake = self.discriminator(H_hat_noisy)
                Y_real = self.discriminator(H_noisy)
                Y_fake_e = self.discriminator(E_hat_noisy)

                D_loss_real = tf.math.reduce_mean(
                    tf.keras.losses.binary_crossentropy(0.9 * tf.ones_like(Y_real), Y_real, from_logits=True)
                )
                D_loss_fake = tf.math.reduce_mean(
                    tf.keras.losses.binary_crossentropy(tf.zeros_like(Y_fake), Y_fake, from_logits=True)
                )
                D_loss_fake_e = tf.math.reduce_mean(
                    tf.keras.losses.binary_crossentropy(tf.zeros_like(Y_fake_e), Y_fake_e, from_logits=True)
                )
                D_loss = D_loss_real + D_loss_fake + gamma * D_loss_fake_e

            D_var_list = self.discriminator.trainable_weights
            D_grads = tape.gradient(D_loss, D_var_list)
            D_grads, _ = tf.clip_by_global_norm(D_grads, 5.0)
            optimizer.apply_gradients(zip(D_grads, D_var_list))
        else:
            H = self.embedder(X)
            E_hat = self.generator(Z)
            H_hat = self.supervisor(E_hat)

            H_noisy = H + tf.random.normal(tf.shape(H), stddev=0.05)
            H_hat_noisy = H_hat + tf.random.normal(tf.shape(H_hat), stddev=0.05)
            E_hat_noisy = E_hat + tf.random.normal(tf.shape(E_hat), stddev=0.05)

            Y_fake = self.discriminator(H_hat_noisy)
            Y_real = self.discriminator(H_noisy)
            Y_fake_e = self.discriminator(E_hat_noisy)

            D_loss_real = tf.math.reduce_mean(tf.keras.losses.binary_crossentropy(0.9 * tf.ones_like(Y_real), Y_real, from_logits=True))
            D_loss_fake = tf.math.reduce_mean(tf.keras.losses.binary_crossentropy(tf.zeros_like(Y_fake), Y_fake, from_logits=True))
            D_loss_fake_e = tf.math.reduce_mean(tf.keras.losses.binary_crossentropy(tf.zeros_like(Y_fake_e), Y_fake_e, from_logits=True))
            D_loss = D_loss_real + D_loss_fake + gamma * D_loss_fake_e

        return D_loss

    def embedding_forward_joint(self, X, optimizer, eta):
        with tf.GradientTape() as tape:
            H = self.embedder(X, training=True)
            X_tilde = self.recovery(H, training=True)
            E_loss_T0 = tf.math.reduce_mean(
                tf.keras.losses.mean_squared_error(X, X_tilde)
            )
            E_loss0 = 10 * tf.math.sqrt(E_loss_T0)

            H_hat_supervise = self.supervisor(H)
            G_loss_S = tf.math.reduce_mean(
                self.mse(H[:, 1:, :], H_hat_supervise[:, :-1, :])
            )
            E_loss = E_loss0 + eta * G_loss_S

        var_list = self.embedder.trainable_weights + self.recovery.trainable_weights
        grads = tape.gradient(E_loss, var_list)
        grads, _ = tf.clip_by_global_norm(grads, 5.0)
        optimizer.apply_gradients(zip(grads, var_list))

        return E_loss

    def generate(self, Z, ori_data_num, ori_time, max_val, min_val, batch_size=32):
        generated = []
        n = Z.shape[0]
        for start in range(0, n, batch_size):
            end = start + batch_size
            Z_mb = Z[start:end]
            E_hat = self.generator(Z_mb, training=False)
            H_hat = self.supervisor(E_hat, training=False)
            generated_data_curr = self.recovery(H_hat, training=False).numpy()
            for i in range(len(Z_mb)):
                curr_len = generated_data_curr.shape[1]
                temp = generated_data_curr[i, :curr_len, :]
                generated.append(temp)
        generated = np.array(generated)
        generated = generated * max_val
        generated = generated + min_val
        return generated


def train_timegan(ori_data, dynamic_time, args, starting_phase='embedding', load_path=None):
    no, seq_len, dim = np.asarray(ori_data).shape
    if args.z_dim == -1: args.z_dim = dim
    ori_time, max_seq_len = extract_time(ori_data)
    args.max_seq_len = max_seq_len
    args.feature_dim = dim
    latent_len = max_seq_len // 4
    model = TimeGAN(args)

    dummy_X = tf.random.uniform(shape=[args.batch_size, args.max_seq_len, args.feature_dim])
    dummy_Z = tf.random.uniform(shape=[args.batch_size, latent_len, args.z_dim])
    dummy_H = model.embedder(dummy_X)
    _ = model.recovery(dummy_H)
    dummy_H_hat = model.generator(dummy_Z)
    _ = model.supervisor(dummy_H)
    _ = model.discriminator(dummy_H_hat)

    if load_path:
        model.embedder.load_weights(os.path.join(load_path, "embedder.h5"))
        model.recovery.load_weights(os.path.join(load_path, "recovery.h5"))
        model.generator.load_weights(os.path.join(load_path, "generator.h5"))
        model.supervisor.load_weights(os.path.join(load_path, "supervisor.h5"))
        model.discriminator.load_weights(os.path.join(load_path, "discriminator.h5"))

    if args.optimizer == 'adam':
        opt_e = tf.keras.optimizers.legacy.Adam(learning_rate=2e-4, beta_1=0.5, beta_2=0.9, epsilon=args.epsilon)
        opt_g = tf.keras.optimizers.legacy.Adam(learning_rate=2e-4, beta_1=0.5, beta_2=0.9, epsilon=args.epsilon)
        opt_d = tf.keras.optimizers.legacy.Adam(learning_rate=5e-5, beta_1=0.5, beta_2=0.9, epsilon=args.epsilon)
    else:
        raise ValueError("Only 'adam' optimizer is supported in this setup.")

    current_time = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    train_log_dir = os.path.join('outputs/tensorboard', current_time + '-' + args.exp_name)
    train_summary_writer = tf.summary.create_file_writer(train_log_dir)

    if starting_phase == 'embedding':
        print('Start Embedding Network Training')
        start = time.time()
        for itt in range(args.embedding_iterations):
            X_mb, T_mb = batch_generator(ori_data, ori_time, args.batch_size, use_tf_data=False)
            step_e_loss = model.recovery_forward(tf.convert_to_tensor(X_mb, dtype=tf.float32), opt_e)
            if itt % 100 == 0:
                print(f'step: {itt}/{args.embedding_iterations}, e_loss: {np.round(np.sqrt(step_e_loss),4)}')
                with train_summary_writer.as_default(): tf.summary.scalar('Embedding_loss', np.round(np.sqrt(step_e_loss),4), step=itt)
        print(f'Train embedding time elapsed: {time.time()-start} sec')

    if starting_phase in ['embedding', 'supervised']:
        print('Start Training with Supervised Loss Only')
        start = time.time()
        for itt in range(args.supervised_iterations):
            X_mb, T_mb = batch_generator(ori_data, ori_time, args.batch_size)
            Z_mb = random_generator(args.batch_size, args.z_dim, [latent_len]*args.batch_size, latent_len)
            step_g_loss_s = model.supervisor_forward(tf.convert_to_tensor(X_mb, dtype=tf.float32), tf.convert_to_tensor(Z_mb, dtype=tf.float32), opt_g)
            if itt % 100 == 0:
                print(f'step: {itt}/{args.supervised_iterations}, s_loss: {np.round(np.sqrt(step_g_loss_s),4)}')
                with train_summary_writer.as_default(): tf.summary.scalar('Supervised_loss', np.round(np.sqrt(step_g_loss_s),4), step=itt)
        print(f'Train Supervisor time elapsed: {time.time()-start} sec')

    print('Start Joint Training')
    start_it = int(load_path.split("step_")[-1]) if load_path and "step_" in load_path else 0
    start = time.time()

    best_score = float('inf')
    collapse_counter = 0

    def get_smooth_weights(itt, args):
        transition_start = args.stage1_iterations - 5000
        transition_end = args.stage1_iterations + 5000
        if itt < transition_start:
            return 100.0, 5.0
        elif itt < transition_end:
            progress = (itt - transition_start) / 10000.0
            s_weight_curr = 100.0 - (90.0 * progress) 
            v_weight_curr = 5.0 - (4.0 * progress)    
            return s_weight_curr, v_weight_curr
        else:
            return 10.0, 1.0

    def get_d_active_prob(itt, args):
        if itt < args.generator_warmup_steps:
            return 0.0
        elif itt < args.generator_warmup_steps + 2000:
            return (itt - args.generator_warmup_steps) / 2000.0
        return 1.0

    for itt in range(start_it, args.joint_iterations):
        s_w, v_w = get_smooth_weights(itt, args)

        for g_more in range(3):
            X_mb, T_mb = batch_generator(ori_data, ori_time, args.batch_size)
            Z_mb = random_generator(args.batch_size, args.z_dim, [latent_len]*args.batch_size, latent_len)
            X_mb_t, Z_mb_t = tf.convert_to_tensor(X_mb, dtype=tf.float32), tf.convert_to_tensor(Z_mb, dtype=tf.float32)
            
            step_g_loss_u, step_g_loss_s, step_g_loss_v = model.generator_forward(X_mb_t, Z_mb_t, opt_g, v_weight=v_w, s_weight=s_w)
            step_e_loss_t0 = model.embedding_forward_joint(X_mb_t, opt_e, args.eta)

        X_mb, T_mb = batch_generator(ori_data, ori_time, args.batch_size)
        Z_mb = random_generator(args.batch_size, args.z_dim, [latent_len]*args.batch_size, latent_len)
        X_mb_t, Z_mb_t = tf.convert_to_tensor(X_mb, dtype=tf.float32), tf.convert_to_tensor(Z_mb, dtype=tf.float32)

        check_d_loss = model.discriminator_forward(X_mb_t, Z_mb_t, opt_d, train_D=False)

        # Change 1: discriminator update threshold raised to 0.4
        if random.random() < get_d_active_prob(itt, args):
            if check_d_loss > 0.4: 
                step_d_loss = model.discriminator_forward(X_mb_t, Z_mb_t, opt_d, train_D=True)
            else:
                step_d_loss = check_d_loss
        else:
            step_d_loss = check_d_loss

        # Change 3: log a visual preview of generated signals every 5000 steps
        if itt % 5000 == 0 and itt > 0:
            Z_preview = random_generator(5, args.z_dim, [latent_len]*5, latent_len)
            Z_preview_t = tf.convert_to_tensor(Z_preview, dtype=tf.float32)
            E_hat_p = model.generator(Z_preview_t, training=False)
            H_hat_p = model.supervisor(E_hat_p, training=False)
            X_preview = model.recovery(H_hat_p, training=False).numpy()

            preview_dir = os.path.join(train_log_dir, "previews")
            os.makedirs(preview_dir, exist_ok=True)

            fig, axs = plt.subplots(5, 1, figsize=(10, 8))
            for i in range(5):
                curr_len = X_preview.shape[1]
                axs[i].plot(X_preview[i, :curr_len, 0], label='Ch0')
                if X_preview.shape[-1] > 1:
                    axs[i].plot(X_preview[i, :curr_len, 1], label='Ch1', alpha=0.7)
                axs[i].set_ylim([-1.2, 1.2])
                axs[i].legend(loc='upper right')
            plt.tight_layout()
            plt.savefig(os.path.join(preview_dir, f"preview_step_{itt}.png"))
            plt.close()

        if itt % 1000 == 0:
            ckpt_dir = os.path.join(train_log_dir, "checkpoints", f"step_{itt}")
            os.makedirs(ckpt_dir, exist_ok=True)
            model.embedder.save_weights(os.path.join(ckpt_dir, "embedder.h5"))
            model.recovery.save_weights(os.path.join(ckpt_dir, "recovery.h5"))
            model.generator.save_weights(os.path.join(ckpt_dir, "generator.h5"))
            model.supervisor.save_weights(os.path.join(ckpt_dir, "supervisor.h5"))
            model.discriminator.save_weights(os.path.join(ckpt_dir, "discriminator.h5"))

            if itt > 10000:
                d_val = float(step_d_loss)
                v_val = float(step_g_loss_v)
                
                score = abs(d_val - 0.6) + 5.0 * v_val

                # Change 2: log the checkpoint-selection score to TensorBoard
                with train_summary_writer.as_default():
                    tf.summary.scalar('Score/best_score', best_score if best_score != float('inf') else score, step=itt)
                    tf.summary.scalar('Score/current_score', score, step=itt)

                if score < best_score:
                    best_score = score
                    best_dir = os.path.join(train_log_dir, "checkpoints", "best")
                    os.makedirs(best_dir, exist_ok=True)
                    model.embedder.save_weights(os.path.join(best_dir, "embedder.h5"))
                    model.recovery.save_weights(os.path.join(best_dir, "recovery.h5"))
                    model.generator.save_weights(os.path.join(best_dir, "generator.h5"))
                    model.supervisor.save_weights(os.path.join(best_dir, "supervisor.h5"))
                    model.discriminator.save_weights(os.path.join(best_dir, "discriminator.h5"))
                    with open(os.path.join(best_dir, "step.txt"), "w") as f:
                        f.write(f"Saved at step {itt}. Best Score: {best_score}")

                if v_val > 0.3:
                    collapse_counter += 1
                else:
                    collapse_counter = 0

                if collapse_counter >= 3:
                    print(f"\n[STOP] Collapse detected at step {itt} (g_loss_v too high for 3k steps)!")
                    print(f"The best model was saved in the 'best' folder with score {best_score:.4f}.")
                    break

        if itt % 100 == 0:
            print(f"step: {itt}/{args.joint_iterations}, d_loss: {np.round(step_d_loss, 4)}, g_loss_u: {np.round(step_g_loss_u, 4)}, g_loss_s: {np.round(np.sqrt(step_g_loss_s), 4)}, g_loss_v: {np.round(step_g_loss_v, 4)}, e_loss_t0: {np.round(np.sqrt(step_e_loss_t0), 4)}")
            with train_summary_writer.as_default():
                tf.summary.scalar('Joint/Discriminator', np.round(step_d_loss, 4), step=itt)
                tf.summary.scalar('Joint/Generator', np.round(step_g_loss_u, 4), step=itt)
                tf.summary.scalar('Joint/Supervisor', np.round(step_g_loss_s, 4), step=itt)
                tf.summary.scalar('Joint/Moments', np.round(step_g_loss_v, 4), step=itt)
                tf.summary.scalar('Joint/Embedding', np.round(step_e_loss_t0, 4), step=itt)
                
                tf.summary.scalar('Weights/s_weight', np.round(s_w, 4), step=itt)
                tf.summary.scalar('Weights/v_weight', np.round(v_w, 4), step=itt)
    
    print(f'Train jointly time elapsed: {time.time()-start} sec')
    model_dir = os.path.join(train_log_dir, "models")
    os.makedirs(model_dir, exist_ok=True)
    model.embedder.save_weights(os.path.join(model_dir, "embedder.h5"))
    model.recovery.save_weights(os.path.join(model_dir, "recovery.h5"))
    model.generator.save_weights(os.path.join(model_dir, "generator.h5"))
    model.supervisor.save_weights(os.path.join(model_dir, "supervisor.h5"))
    model.discriminator.save_weights(os.path.join(model_dir, "discriminator.h5"))
    print(f"[INFO] Saved TimeGAN models to: {model_dir}")
    return None, train_log_dir